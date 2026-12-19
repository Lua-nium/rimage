--!optimize 2
--!strict
--[[
 Tensor Engine
 It works by calculating in way PyTorch intended to do
 and writes to buffer
 And here is the math that kills every developer
 Beware:
  reading this can make you cry
]]
local Tensor = {}

type Blob = { data: buffer, shape: {number} }
type Img = { data: buffer, w: number, h: number, c: number }

-- Cache the buffer functions for maximum speed
local readf32 = buffer.readf32
local writef32 = buffer.writef32

-- linear: (inDim) @ W^T + b → (outDim); W.shape = {outDim, inDim}
@native
function Tensor.linear(x: buffer, W: Blob, b: Blob): buffer
	local outDim, inDim = W.shape[1], W.shape[2]
	local y = buffer.create(outDim * 4)
	local wd, bd = W.data, b.data
	for o = 0, outDim - 1 do
		local s = readf32(bd, o * 4)
		local base = o * inDim * 4
		for i = 0, inDim - 1 do
			s += readf32(x, i * 4) * readf32(wd, base + i * 4)
		end
		writef32(y, o * 4, s)
	end
	return y
end

-- ConvTranspose2d — PyTorch weight layout: (cin, cout, kH, kW)
@native
function Tensor.convT(x: Img, W: Blob, b: Blob, stride: number, pad: number, outW: number, outH: number): Img
	local cin, cout = W.shape[1], W.shape[2]
	local kh, kw = W.shape[3], W.shape[4]
	local khkw = kh * kw
	local xd, wd, bd = x.data, W.data, b.data
	local out = buffer.create(outW * outH * cout * 4)

	for i = 0, outW * outH * cout - 1 do
		writef32(out, i * 4, readf32(bd, (i % cout) * 4))
	end

	for iy = 0, x.h - 1 do
		if iy % 8 == 0 then task.wait() end -- Yields CPU to prevent freezing
		for ix = 0, x.w - 1 do
			local ibase = (iy * x.w + ix) * cin * 4
			for ic = 0, cin - 1 do
				local xv = readf32(xd, ibase + ic * 4)
				if xv ~= 0 then
					local w_ic = ic * cout * khkw
					for ky = 0, kh - 1 do
						local oy = iy * stride + ky - pad
						if oy >= 0 and oy < outH then
							for kx = 0, kw - 1 do
								local ox = ix * stride + kx - pad
								if ox >= 0 and ox < outW then
									local obase = (oy * outW + ox) * cout * 4
									local wk = (w_ic + ky * kw + kx) * 4
									for oc = 0, cout - 1 do
										local oIdx = obase + oc * 4
										writef32(out, oIdx, readf32(out, oIdx) + xv * readf32(wd, wk + oc * khkw * 4))
									end
								end
							end
						end
					end
				end
			end
		end
	end
	return { data = out, w = outW, h = outH, c = cout }
end

-- Conv2d — PyTorch weight layout: (cout, cin, kH, kW)
@native
function Tensor.conv(x: Img, W: Blob, b: Blob, stride: number, pad: number): Img
	local cout, cin = W.shape[1], W.shape[2]
	local kh, kw = W.shape[3], W.shape[4]
	local khkw = kh * kw
	local ow = math.floor((x.w + 2 * pad - kw) / stride) + 1
	local oh = math.floor((x.h + 2 * pad - kh) / stride) + 1
	local out = buffer.create(ow * oh * cout * 4)
	local xd, wd, bd = x.data, W.data, b.data

	for oy = 0, oh - 1 do
		local iyb = oy * stride - pad
		for ox = 0, ow - 1 do
			local ixb = ox * stride - pad
			local obase = (oy * ow + ox) * cout * 4
			for oc = 0, cout - 1 do
				local s = readf32(bd, oc * 4)
				for ky = 0, kh - 1 do
					local iy = iyb + ky
					if iy >= 0 and iy < x.h then
						for kx = 0, kw - 1 do
							local ix = ixb + kx
							if ix >= 0 and ix < x.w then
								local xb = (iy * x.w + ix) * cin * 4
								local wb = (oc * cin * khkw + ky * kw + kx) * 4
								for ic = 0, cin - 1 do
									s += readf32(xd, xb + ic * 4) * readf32(wd, wb + ic * khkw * 4)
								end
							end
						end
					end
				end
				writef32(out, obase + oc * 4, s)
			end
		end
	end
	return { data = out, w = ow, h = oh, c = cout }
end

@native
function Tensor.relu_(x: Img): Img
	local n = x.w * x.h * x.c
	for i = 0, n - 1 do
		local idx = i * 4
		if readf32(x.data, idx) < 0 then writef32(x.data, idx, 0) end
	end
	return x
end

@native
function Tensor.tanh_(x: Img): Img
	local n = x.w * x.h * x.c
	for i = 0, n - 1 do
		local idx = i * 4
		writef32(x.data, idx, math.tanh(readf32(x.data, idx)))
	end
	return x
end

return Tensor
