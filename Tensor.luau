--!optimize 2
--!strict
local Tensor = {}

type Blob = { data: buffer, shape: {number} }
type Img = { data: buffer, w: number, h: number, c: number }

local readf32 = buffer.readf32
local writef32 = buffer.writef32

@native
function Tensor.linear(x: buffer, W: Blob, b: Blob): buffer
	local outDim, inDim = W.shape[1], W.shape[2]
	local y = buffer.create(outDim * 4)
	local wd, bd = W.data, b.data
	local xLen, wdLen, bdLen = buffer.len(x), buffer.len(wd), buffer.len(bd)

	for o = 0, outDim - 1 do
		local bIdx = o * 4
		local s = if bIdx + 3 < bdLen then readf32(bd, bIdx) else 0
		local base = o * inDim * 4
		for i = 0, inDim - 1 do
			local xIdx = i * 4
			local wIdx = base + i * 4
			if xIdx + 3 < xLen and wIdx + 3 < wdLen then
				s += readf32(x, xIdx) * readf32(wd, wIdx)
			end
		end
		writef32(y, o * 4, s)
	end
	return y
end

@native
function Tensor.convT(x: Img, W: Blob, b: Blob, stride: number, pad: number, outW: number, outH: number): Img
	local cin, cout = W.shape[1], W.shape[2]
	local kh, kw = W.shape[3], W.shape[4]
	local khkw = kh * kw
	local xd, wd, bd = x.data, W.data, b.data
	local out = buffer.create(outW * outH * cout * 4)
	local outLen = buffer.len(out)
	local xdLen = buffer.len(xd)
	local wdLen = buffer.len(wd)
	local bdLen = buffer.len(bd)

	for i = 0, outW * outH * cout - 1 do
		local bIdx = (i % cout) * 4
		local bVal = if bIdx + 3 < bdLen then readf32(bd, bIdx) else 0
		writef32(out, i * 4, bVal)
	end

	for iy = 0, x.h - 1 do
		if iy % 4 == 0 then
			task.wait()
		end
		for ix = 0, x.w - 1 do
			local ibase = (iy * x.w + ix) * cin * 4
			for ic = 0, cin - 1 do
				local xIdx = ibase + ic * 4
				if xIdx + 3 < xdLen then
					local xv = readf32(xd, xIdx)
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
											local wIdx = wk + oc * khkw * 4
											if oIdx + 3 < outLen and wIdx + 3 < wdLen then
												writef32(out, oIdx, readf32(out, oIdx) + xv * readf32(wd, wIdx))
											end
										end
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

@native
function Tensor.relu_(x: Img): Img
	local n = x.w * x.h * x.c
	local len = buffer.len(x.data)
	for i = 0, n - 1 do
		local idx = i * 4
		if idx + 3 < len and readf32(x.data, idx) < 0 then
			writef32(x.data, idx, 0)
		end
	end
	return x
end

@native
function Tensor.tanh_(x: Img): Img
	local n = x.w * x.h * x.c
	local len = buffer.len(x.data)
	for i = 0, n - 1 do
		local idx = i * 4
		if idx + 3 < len then
			writef32(x.data, idx, math.tanh(readf32(x.data, idx)))
		end
	end
	return x
end

return Tensor
