/*
* Copyright 2020 Axel Waggershauser
*/
// SPDX-License-Identifier: Apache-2.0

#include "BinaryBitmap.h"

#include "BitMatrix.h"

namespace ZXing {

struct BinaryBitmap::Cache
{
	std::shared_ptr<const BitMatrix> matrix, transposed;
};

BitMatrix BinaryBitmap::binarize(const uint8_t threshold) const
{
	BitMatrix res(width(), height());

	if (_buffer.pixStride() == 1 && _buffer.rowStride() == _buffer.width()) {
		// Specialize for a packed buffer with pixStride 1 to support auto vectorization (16x speedup on AVX2)
		auto dst = res.row(0).begin();
		for (auto src = _buffer.data(0, 0), end = _buffer.data(0, height()); src != end; ++src, ++dst)
			*dst = (*src <= threshold) * BitMatrix::SET_V;
	} else {
		auto processLine = [&res, threshold](int y, const auto* src, const int stride) {
			for (auto& dst : res.row(y)) {
				dst = (*src <= threshold) * BitMatrix::SET_V;
				src += stride;
			}
		};
		for (int y = 0; y < res.height(); ++y) {
			auto src = _buffer.data(0, y) + GreenIndex(_buffer.format());
			// Specialize the inner loop for strides 1 and 4 to support auto vectorization
			switch (_buffer.pixStride()) {
			case 1: processLine(y, src, 1); break;
			case 4: processLine(y, src, 4); break;
			default: processLine(y, src, _buffer.pixStride()); break;
			}
		}
	}

	return res;
}

BinaryBitmap::BinaryBitmap(const ImageView& buffer) : _cache(new Cache), _buffer(buffer) {}

BinaryBitmap::~BinaryBitmap() = default;

const BitMatrix* BinaryBitmap::getBitMatrix(bool transposed) const
{
	if (!_cache->matrix) {
		_cache->matrix = getBlackMatrix();
	}
	if (transposed) {
		if (!_cache->transposed) {
			auto copy = std::make_shared<BitMatrix>(_cache->matrix->copy());
			copy->rotate90();
			_cache->transposed = std::move(copy);
		}
		return _cache->transposed.get();
	}
	return _cache->matrix.get();
}

void BinaryBitmap::invert()
{
	if (_cache->matrix)
		const_cast<BitMatrix*>(_cache->matrix.get())->flipAll();

	if (_cache->transposed)
		const_cast<BitMatrix*>(_cache->transposed.get())->flipAll();

	_inverted = !_inverted;
}

static void Dilate3x3(const BitMatrix& in, BitMatrix& out, std::vector<uint8_t>& rowBuf0, std::vector<uint8_t>& rowBuf1,
					  std::vector<uint8_t>& rowBuf2)
{
	const int w = in.width();
	const int h = in.height();
	assert(h >= 3 && w >= 3);

	auto horizOr = [w](const uint8_t* __restrict src, uint8_t* __restrict dst) {
		for (int x = 1; x < w - 1; ++x)
			dst[x] = src[x - 1] | src[x] | src[x + 1];
	};

	uint8_t* r0 = rowBuf0.data();
	uint8_t* r1 = rowBuf1.data();
	uint8_t* r2 = rowBuf2.data();
	horizOr(in.row(0).begin(), r0);
	horizOr(in.row(1).begin(), r1);

	for (int y = 1; y < h - 1; ++y) {
		horizOr(in.row(y + 1).begin(), r2);
		uint8_t* __restrict dst = out.row(y).begin();
		for (int x = 1; x < w - 1; ++x)
			dst[x] = r0[x] | r1[x] | r2[x];
		auto* tmp = r0;
		r0 = r1;
		r1 = r2;
		r2 = tmp;
	}
}

static void Erode3x3(const BitMatrix& in, BitMatrix& out, std::vector<uint8_t>& rowBuf0, std::vector<uint8_t>& rowBuf1,
					 std::vector<uint8_t>& rowBuf2)
{
	const int w = in.width();
	const int h = in.height();
	assert(h >= 3 && w >= 3);

	auto horizAnd = [w](const uint8_t* __restrict src, uint8_t* __restrict dst) {
		for (int x = 1; x < w - 1; ++x)
			dst[x] = src[x - 1] & src[x] & src[x + 1];
	};

	uint8_t* r0 = rowBuf0.data();
	uint8_t* r1 = rowBuf1.data();
	uint8_t* r2 = rowBuf2.data();
	horizAnd(in.row(0).begin(), r0);
	horizAnd(in.row(1).begin(), r1);

	for (int y = 1; y < h - 1; ++y) {
		horizAnd(in.row(y + 1).begin(), r2);
		uint8_t* __restrict dst = out.row(y).begin();
		for (int x = 1; x < w - 1; ++x)
			dst[x] = r0[x] & r1[x] & r2[x];
		auto* tmp = r0;
		r0 = r1;
		r1 = r2;
		r2 = tmp;
	}
}

void BinaryBitmap::close()
{
	if (_buffer.width() < 3 || _buffer.height() < 3)
		return;

	if (_cache->matrix) {
		auto& matrix = *const_cast<BitMatrix*>(_cache->matrix.get());
		BitMatrix tmp(matrix.width(), matrix.height());
		std::vector<uint8_t> r0(matrix.width()), r1(matrix.width()), r2(matrix.width());

		// separable 3x3 morphological closing (dilate then erode)
		Dilate3x3(matrix, tmp, r0, r1, r2);
		Erode3x3(tmp, matrix, r0, r1, r2);
	}
	_cache->transposed.reset();
	_closed = true;
}

} // ZXing
