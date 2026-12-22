/*
 * Copyright 2016 Nu-book Inc.
 * Copyright 2023 Axel Waggershauser
 */
// SPDX-License-Identifier: Apache-2.0

#include "ReadBarcode.h"
#include "ZXAlgorithms.h"

#include <algorithm>
#include <emscripten/bind.h>
#include <emscripten/val.h>
#include <memory>
#include <stdexcept>
#include <string>

#if ZXING_WASM_IMAGE_DECODING
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#endif

using namespace ZXing;

struct ReadResult
{
	std::string format{};
	std::string text{};
	emscripten::val bytes;
	std::string error{};
	Position position{};
	std::string symbologyIdentifier{};
};

struct WasmReaderOptions
{
	std::string formats{};
	bool tryHarder = true;
	bool tryRotate = true;
	bool tryInvert = true;
	bool tryDownscale = true;
	bool tryDenoise = false;
	bool isPure = false;
	bool returnErrors = false;
	std::string binarizer = "LocalAverage";
	int downscaleFactor = 3;
	int downscaleThreshold = 500;
	int minLineCount = 2;
	int maxNumberOfSymbols = 0xff;
};

static Binarizer ParseBinarizer(const std::string& name)
{
	if (name == "GlobalHistogram")
		return Binarizer::GlobalHistogram;
	if (name == "FixedThreshold")
		return Binarizer::FixedThreshold;
	if (name == "BoolCast")
		return Binarizer::BoolCast;
	return Binarizer::LocalAverage;
}

std::vector<ReadResult> readBarcodesWithReaderOptions(ImageView iv, const ReaderOptions& opts)
{
	try {
		auto barcodes = ReadBarcodes(iv, opts);

		std::vector<ReadResult> readResults{};
		readResults.reserve(barcodes.size());

		thread_local const emscripten::val Uint8Array = emscripten::val::global("Uint8Array");

		for (auto&& barcode : barcodes) {
			const auto& bytes = barcode.bytes();
			readResults.push_back({
				ToString(barcode.format()),
				barcode.text(),
				Uint8Array.new_(emscripten::typed_memory_view(bytes.size(), bytes.data())),
				ToString(barcode.error()),
				barcode.position(),
				barcode.symbologyIdentifier()
			});
		}

		return readResults;
	} catch (const std::exception& e) {
		return {{"", "", {}, e.what()}};
	} catch (...) {
		return {{"", "", {}, "Unknown error"}};
	}
	return {};
}

std::vector<ReadResult> readBarcodes(ImageView iv, bool tryHarder, const std::string& format, int maxSymbols)
{
	auto opts = ReaderOptions()
		.tryHarder(tryHarder)
		.tryRotate(tryHarder)
		.tryInvert(tryHarder)
		.tryDownscale(tryHarder)
		.tryDenoise(tryHarder)
		.formats(BarcodeFormatsFromString(format))
//		.returnErrors(maxSymbols > 1)
		.maxNumberOfSymbols(maxSymbols);

	return readBarcodesWithReaderOptions(iv, opts);
}

static ReaderOptions ToReaderOptions(const WasmReaderOptions& wasmOpts)
{
	return ReaderOptions()
		.formats(BarcodeFormatsFromString(wasmOpts.formats))
		.tryHarder(wasmOpts.tryHarder)
		.tryRotate(wasmOpts.tryRotate)
		.tryInvert(wasmOpts.tryInvert)
		.tryDownscale(wasmOpts.tryDownscale)
		.tryDenoise(wasmOpts.tryDenoise)
		.isPure(wasmOpts.isPure)
		.returnErrors(wasmOpts.returnErrors)
		.binarizer(ParseBinarizer(wasmOpts.binarizer))
		.downscaleFactor(static_cast<uint8_t>(std::clamp(wasmOpts.downscaleFactor, 2, 4)))
		.downscaleThreshold(static_cast<uint16_t>(std::max(0, wasmOpts.downscaleThreshold)))
		.minLineCount(static_cast<uint8_t>(std::max(1, wasmOpts.minLineCount)))
		.maxNumberOfSymbols(static_cast<uint8_t>(std::clamp(wasmOpts.maxNumberOfSymbols, 0, 255)));
}

#if ZXING_WASM_IMAGE_DECODING
std::vector<ReadResult> readBarcodesFromImage(int bufferPtr, int bufferLength, bool tryHarder, std::string format, int maxSymbols)
{
	if (bufferPtr == 0 || bufferLength <= 0)
		return {{"", "", {}, "Invalid empty image buffer"}};
	int width, height, channels;
	std::unique_ptr<stbi_uc, void (*)(void*)> buffer(
		stbi_load_from_memory(reinterpret_cast<const unsigned char*>(bufferPtr), bufferLength, &width, &height, &channels, 1),
		stbi_image_free);
	if (buffer == nullptr)
		return {{"", "", {}, "Error loading image"}};

	return readBarcodes({buffer.get(), width, height, ImageFormat::Lum}, tryHarder, format, maxSymbols);
}

std::vector<ReadResult> readBarcodesFromImageWithOptions(int bufferPtr, int bufferLength, WasmReaderOptions wasmOpts)
{
	if (bufferPtr == 0 || bufferLength <= 0)
		return {{"", "", {}, "Invalid empty image buffer"}};
	int width, height, channels;
	std::unique_ptr<stbi_uc, void (*)(void*)> buffer(
		stbi_load_from_memory(reinterpret_cast<const unsigned char*>(bufferPtr), bufferLength, &width, &height, &channels, 1),
		stbi_image_free);
	if (buffer == nullptr)
		return {{"", "", {}, "Error loading image"}};

	return readBarcodesWithReaderOptions({buffer.get(), width, height, ImageFormat::Lum}, ToReaderOptions(wasmOpts));
}

ReadResult readBarcodeFromImage(int bufferPtr, int bufferLength, bool tryHarder, std::string format)
{
	return FirstOrDefault(readBarcodesFromImage(bufferPtr, bufferLength, tryHarder, format, 1));
}
#endif

std::vector<ReadResult> readBarcodesFromPixmap(int bufferPtr, int imgWidth, int imgHeight, bool tryHarder, std::string format, int maxSymbols)
{
	return readBarcodes({reinterpret_cast<uint8_t*>(bufferPtr), imgWidth, imgHeight, ImageFormat::RGBA}, tryHarder, format, maxSymbols);
}

ReadResult readBarcodeFromPixmap(int bufferPtr, int imgWidth, int imgHeight, bool tryHarder, std::string format)
{
	return FirstOrDefault(readBarcodesFromPixmap(bufferPtr, imgWidth, imgHeight, tryHarder, format, 1));
}

std::vector<ReadResult> readBarcodesFromGrayscale(int bufferPtr, int imgWidth, int imgHeight, bool tryHarder, std::string format, int maxSymbols)
{
	return readBarcodes({reinterpret_cast<uint8_t*>(bufferPtr), imgWidth, imgHeight, ImageFormat::Lum}, tryHarder, format, maxSymbols);
}

std::vector<ReadResult> readBarcodesFromBuffer(int bufferPtr, int imgWidth, int imgHeight, int channels, WasmReaderOptions wasmOpts)
{
	if (bufferPtr == 0 || imgWidth <= 0 || imgHeight <= 0)
		return {{"", "", {}, "Invalid buffer or image dimensions"}};
	ImageFormat fmt = ImageFormat::RGBA;
	if (channels == 1)
		fmt = ImageFormat::Lum;
	else if (channels == 3)
		fmt = ImageFormat::RGB;
	else if (channels != 4)
		return {{"", "", {}, "Unsupported channel count (expected 1, 3, or 4)"}};

	return readBarcodesWithReaderOptions({reinterpret_cast<uint8_t*>(bufferPtr), imgWidth, imgHeight, fmt}, ToReaderOptions(wasmOpts));
}

EMSCRIPTEN_BINDINGS(BarcodeReader)
{
	using namespace emscripten;

	value_object<WasmReaderOptions>("ReaderOptions")
		.field("formats", &WasmReaderOptions::formats)
		.field("tryHarder", &WasmReaderOptions::tryHarder)
		.field("tryRotate", &WasmReaderOptions::tryRotate)
		.field("tryInvert", &WasmReaderOptions::tryInvert)
		.field("tryDownscale", &WasmReaderOptions::tryDownscale)
		.field("tryDenoise", &WasmReaderOptions::tryDenoise)
		.field("isPure", &WasmReaderOptions::isPure)
		.field("returnErrors", &WasmReaderOptions::returnErrors)
		.field("binarizer", &WasmReaderOptions::binarizer)
		.field("downscaleFactor", &WasmReaderOptions::downscaleFactor)
		.field("downscaleThreshold", &WasmReaderOptions::downscaleThreshold)
		.field("minLineCount", &WasmReaderOptions::minLineCount)
		.field("maxNumberOfSymbols", &WasmReaderOptions::maxNumberOfSymbols);

	value_object<ReadResult>("ReadResult")
		.field("format", &ReadResult::format)
		.field("text", &ReadResult::text)
		.field("bytes", &ReadResult::bytes)
		.field("error", &ReadResult::error)
		.field("position", &ReadResult::position)
		.field("symbologyIdentifier", &ReadResult::symbologyIdentifier);

	value_object<ZXing::PointI>("Point").field("x", &ZXing::PointI::x).field("y", &ZXing::PointI::y);

	value_object<ZXing::Position>("Position")
		.field("topLeft", emscripten::index<0>())
		.field("topRight", emscripten::index<1>())
		.field("bottomRight", emscripten::index<2>())
		.field("bottomLeft", emscripten::index<3>());

	register_vector<ReadResult>("vector<ReadResult>");

#if ZXING_WASM_IMAGE_DECODING
	function("readBarcodeFromImage", &readBarcodeFromImage);
	function("readBarcodesFromImage", &readBarcodesFromImage);
	function("readBarcodesFromImageWithOptions", &readBarcodesFromImageWithOptions);
#endif
	function("readBarcodeFromPixmap", &readBarcodeFromPixmap);
	function("readBarcodesFromPixmap", &readBarcodesFromPixmap);
	function("readBarcodesFromGrayscale", &readBarcodesFromGrayscale);
	function("readBarcodesFromBuffer", &readBarcodesFromBuffer);
};
