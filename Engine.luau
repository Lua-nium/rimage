--!optimize 2
--!strict
local Tensor = require(script.Parent.Tensor)
local Config = require(script.Parent.Config)
local WeightsFolder = script.Parent:WaitForChild("Weights")

local Engine = {}
Engine.__index = Engine

type Blob = { data: buffer, shape: {number} }
type Weights = { [string]: Blob }
type Img = { data: buffer, w: number, h: number, c: number }

export type EngineInstance = typeof(setmetatable({} :: {
	editableImage: EditableImage,
	weights: Weights,
	pixelBuffer: buffer,
	z_buf: buffer,
	zt_buf: buffer,
	zero_text: buffer,
}, Engine))

local readf32 = buffer.readf32
local writef32 = buffer.writef32
local writeu8 = buffer.writeu8
local copy = buffer.copy

local B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
local LUT = {}
for i = 1, #B64 do LUT[string.byte(B64, i)] = i - 1 end

local function b64decodeToBuffer(s: string): buffer
	local nchars = #s
	local pad = 0
	if nchars >= 1 and string.sub(s, nchars, nchars) == "=" then pad += 1 end
	if nchars >= 2 and string.sub(s, nchars - 1, nchars - 1) == "=" then pad += 1 end
	local total = math.floor(nchars / 4) * 3 - pad
	local out = buffer.create(total)
	local bi = 0
	for i = 1, nchars, 4 do
		local a = LUT[string.byte(s, i)] or 0
		local b = LUT[string.byte(s, i + 1)] or 0
		local c = LUT[string.byte(s, i + 2)] or 0
		local d = LUT[string.byte(s, i + 3)] or 0
		local bits = a * 262144 + b * 4096 + c * 64 + d
		if bi < total then writeu8(out, bi, math.floor(bits / 65536) % 256); bi += 1 end
		if bi < total then writeu8(out, bi, math.floor(bits / 256) % 256); bi += 1 end
		if bi < total then writeu8(out, bi, bits % 256); bi += 1 end
	end
	return out
end

function Engine.loadWeights(): Weights
	local pieces: {string} = {}
	for i = 1, Config.n_parts do
		local what = WeightsFolder:WaitForChild("Part" .. i, 2)
		if what then
			pieces[i] = (require :: any)(what)
		else
			warn("There's no part " .. i .. " in the Weights folder.")
		end
	end
	local raw = b64decodeToBuffer(table.concat(pieces))
	local rawLen = buffer.len(raw)
	local W: Weights = {}
	local blobs = Config.blobs :: { [string]: { n: number, offset: number, scale: number, shape: {number} } }
	for name, meta in pairs(blobs) do
		local out = buffer.create(meta.n * 4)
		for i = 0, meta.n - 1 do
			local srcIdx = meta.offset + i
			local val = if srcIdx < rawLen then (buffer.readu8(raw, srcIdx) - 128) * meta.scale else 0
			writef32(out, i * 4, val)
		end
		W[name] = { data = out, shape = meta.shape }
	end
	return W
end

local CHAR2IDX = {}
do local idx = 1; for i = 32, 126 do CHAR2IDX[string.char(i)] = idx; idx += 1 end end

@native
local function encodeText(W: Weights, text: string): buffer
	local ids = table.create(Config.max_len, 0)
	local n = math.min(#text, Config.max_len)
	for i = 1, n do ids[i] = CHAR2IDX[string.sub(text, i, i):lower()] or 0 end

	local L = Config.max_len
	local E = Config.text_embed

	local x_buf = buffer.create(L * E * 4)
	local mask_buf = buffer.create(L * 4)
	local xd = W["text.embed.w"].data
	local pd = W["text.pos"].data

	-- 1. Embedding + Positional + Mask
	for i = 0, L - 1 do
		local id = ids[i + 1]
		local m = if id ~= 0 then 1.0 else 0.0
		writef32(mask_buf, i * 4, m)
		for e = 0, E - 1 do
			local idx = (i * E + e) * 4
			local emb = if id ~= 0 then readf32(xd, (id * E + e) * 4) else 0
			local pos = readf32(pd, idx)
			writef32(x_buf, idx, (emb + pos) * m)
		end
	end

	-- 2. Conv1d + SiLU
	local conv_w = W["text.conv.w"]
	local conv_b = W["text.conv.b"]
	local conv_out = buffer.create(L * E * 4)
	local wd, bd = conv_w.data, conv_b.data

	for i = 0, L - 1 do
		for o = 0, E - 1 do
			local sum = readf32(bd, o * 4)
			for k = 0, 2 do
				local idx = i + k - 1
				if idx >= 0 and idx < L then
					local x_base = idx * E * 4
					for c = 0, E - 1 do
						local w_idx = (o * E * 3 + c * 3 + k) * 4
						sum += readf32(x_buf, x_base + c * 4) * readf32(wd, w_idx)
					end
				end
			end
			local silu = sum * (1 / (1 + math.exp(-sum)))
			local m = readf32(mask_buf, i * 4)
			writef32(conv_out, (i * E + o) * 4, silu * m)
		end
	end

	-- 3. Mean Pooling
	local denom = 0.0
	local pooled = buffer.create(E * 4)
	for i = 0, L - 1 do
		denom += readf32(mask_buf, i * 4)
		for e = 0, E - 1 do
			local idx = e * 4
			writef32(pooled, idx, readf32(pooled, idx) + readf32(conv_out, (i * E + e) * 4))
		end
	end
	denom = math.max(denom, 1.0)
	for e = 0, E - 1 do
		local idx = e * 4
		writef32(pooled, idx, readf32(pooled, idx) / denom)
	end

	-- 4. FC1 -> SiLU -> FC2
	local h = Tensor.linear(pooled, W["text.fc1.w"], W["text.fc1.b"])
	local hd = W["text.fc1.w"].shape[1]
	for i = 0, hd - 1 do
		local idx = i * 4
		local val = readf32(h, idx)
		local silu = val * (1 / (1 + math.exp(-val)))
		writef32(h, idx, silu)
	end
	return Tensor.linear(h, W["text.fc2.w"], W["text.fc2.b"])
end

@native
local function generateSingle(W: Weights, prompt: string, rng: Random, z_buf: buffer, zt_buf: buffer, zero_text: buffer, isPrep: boolean, temperature: number): Img
	local text: buffer = if isPrep then zero_text else encodeText(W, prompt)

	for i = 0, Config.z_dim - 1 do
		local u1 = math.max(rng:NextNumber(), 1e-7)
		local u2 = rng:NextNumber()
		writef32(z_buf, i * 4, temperature * math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2))
	end

	copy(zt_buf, 0, z_buf)
	copy(zt_buf, Config.z_dim * 4, text)

	local fc = Tensor.linear(zt_buf, W["gen.fc.w"], W["gen.fc.b"])
	local start_size = math.max(1, math.floor(Config.img_size / (2 ^ Config.n_up)))
	local img: Img = { data = fc, w = start_size, h = start_size, c = Config.base * 4 }

	for i = 1, Config.n_up do
		local outW = math.min(img.w * 2, Config.img_size)
		local outH = math.min(img.h * 2, Config.img_size)
		img = Tensor.convT(img, W["gen.up" .. i .. ".w"], W["gen.up" .. i .. ".b"], 2, 1, outW, outH)
		if i < Config.n_up then
			Tensor.relu_(img)
		else
			Tensor.tanh_(img)
		end
	end
	return img
end

-- ───────────── pixels out (Fixed Auto-Contrast + Gentle Sharpening) ─────────────
@native
local function writeImage(img: Img, dst: buffer)
	local c = img.c
	local w, h = img.w, img.h
	local data = img.data

	local minAll, maxAll = math.huge, -math.huge

	-- 1. Find global min/max (prevents color glitching)
	for i = 0, w * h - 1 do
		local s = i * c * 4
		local r = readf32(data, s)
		local g = readf32(data, s + 4)
		local b = readf32(data, s + 8)
		if r == r and r < minAll then minAll = r end
		if r == r and r > maxAll then maxAll = r end
		if g == g and g < minAll then minAll = g end
		if g == g and g > maxAll then maxAll = g end
		if b == b and b < minAll then minAll = b end
		if b == b and b > maxAll then maxAll = b end
	end

	if minAll == math.huge then minAll, maxAll = -1, 1 end
	local rangeAll = math.max(maxAll - minAll, 0.01)

	for y = 0, h - 1 do
		if y % 16 == 0 then task.wait() end

		local yU = if y > 0 then y - 1 else 0
		local yD = if y < h - 1 then y + 1 else h - 1

		local rowOffset = y * w * c * 4
		local rowOffsetU = yU * w * c * 4
		local rowOffsetD = yD * w * c * 4

		for x = 0, w - 1 do
			local xL = if x > 0 then x - 1 else 0
			local xR = if x < w - 1 then x + 1 else w - 1

			local idx = rowOffset + x * c * 4
			local idxL = rowOffset + xL * c * 4
			local idxR = rowOffset + xR * c * 4
			local idxU = rowOffsetU + x * c * 4
			local idxD = rowOffsetD + x * c * 4

			local r = readf32(data, idx)
			local g = readf32(data, idx + 4)
			local b = readf32(data, idx + 8)

			-- 2. Gentle blur calculation
			local r_blur = (readf32(data, idxL) + readf32(data, idxR) + readf32(data, idxU) + readf32(data, idxD)) / 4
			local g_blur = (readf32(data, idxL + 4) + readf32(data, idxR + 4) + readf32(data, idxU + 4) + readf32(data, idxD + 4)) / 4
			local b_blur = (readf32(data, idxL + 8) + readf32(data, idxR + 8) + readf32(data, idxU + 8) + readf32(data, idxD + 8)) / 4

			-- 3. Sharpening (Lowered to 0.15 so it matches Python preview)
			r = r + (r - r_blur) * 0.15
			g = g + (g - g_blur) * 0.15
			b = b + (b - b_blur) * 0.15

			-- 4. Global Contrast
			r = math.clamp((r - minAll) / rangeAll, 0, 1)
			g = math.clamp((g - minAll) / rangeAll, 0, 1)
			b = math.clamp((b - minAll) / rangeAll, 0, 1)

			local o = (y * w + x) * 4
			writeu8(dst, o,     math.clamp(math.floor(r * 255 + 0.5), 0, 255))
			writeu8(dst, o + 1, math.clamp(math.floor(g * 255 + 0.5), 0, 255))
			writeu8(dst, o + 2, math.clamp(math.floor(b * 255 + 0.5), 0, 255))
			writeu8(dst, o + 3, 255)
		end
	end
end

function Engine.new(editableImage: EditableImage): EngineInstance
	local self = setmetatable({
		editableImage = editableImage,
		weights = Engine.loadWeights(),
		pixelBuffer = buffer.create(Config.img_size * Config.img_size * 4),
		z_buf = buffer.create(Config.z_dim * 4),
		zt_buf = buffer.create((Config.z_dim + Config.text_dim) * 4),
		zero_text = buffer.create(Config.text_dim * 4),
	}, Engine)
	return self
end

@native
function Engine.generate(self: EngineInstance, prompt: string, temperature: number?, seedR: number?, isPreparation: boolean?)
	local T = math.clamp(temperature or 1.0, 0.05, 3.0)

	local seed = math.clamp(seedR or 2166136261, -9007199254740991, 9007199254740991)
	for i = 1, #prompt do
		seed = bit32.bxor(seed, string.byte(prompt, i))
		seed = (seed * 16777619) % 4294967296
	end
	local rng = Random.new(seed)

	if not isPreparation then
		local img = generateSingle(self.weights, prompt, rng, self.z_buf, self.zt_buf, self.zero_text, false, T)
		writeImage(img, self.pixelBuffer)
		local outW = math.clamp(img.w, 1, Config.img_size)
		local outH = math.clamp(img.h, 1, Config.img_size)
		self.editableImage:WritePixelsBuffer(Vector2.zero, Vector2.new(outW, outH), self.pixelBuffer)
	else
		warn("Warm up. Not actual generation.")
		generateSingle(self.weights, "", rng, self.z_buf, self.zt_buf, self.zero_text, true, T)
		warn("Warm up done.")
	end
end

return Engine
