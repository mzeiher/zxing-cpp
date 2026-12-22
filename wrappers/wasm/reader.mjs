import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import path from "node:path";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ZXingFactory = require(path.join(__dirname, "zxing_reader.js"));

export const DEFAULT_READER_OPTIONS = Object.freeze({
	formats: "",
	tryHarder: true,
	tryRotate: true,
	tryInvert: true,
	tryDownscale: true,
	tryDenoise: false,
	isPure: false,
	returnErrors: false,
	binarizer: "LocalAverage",
	downscaleFactor: 3,
	downscaleThreshold: 500,
	minLineCount: 2,
	maxNumberOfSymbols: 255,
});

let modulePromise = null;
let scratchPtr = 0;
let scratchCap = 0;

export async function getZXingModule() {
	if (!modulePromise) {
		modulePromise = ZXingFactory();
	}
	return modulePromise;
}

function toUint8Array(input, name) {
	if (input instanceof Uint8Array) {
		return input;
	}
	if (ArrayBuffer.isView(input)) {
		return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
	}
	throw new TypeError(`${name} must be a Uint8Array or ArrayBufferView`);
}

function ensureBuffer(mod, byteLength) {
	if (!Number.isSafeInteger(byteLength) || byteLength <= 0) {
		throw new RangeError(`Buffer byteLength must be a positive integer (got ${byteLength})`);
	}
	if (byteLength > scratchCap || !scratchPtr) {
		if (scratchPtr) {
			mod._free(scratchPtr);
			scratchPtr = 0;
			scratchCap = 0;
		}
		const ptr = mod._malloc(byteLength);
		if (!ptr) {
			throw new Error(`WASM _malloc failed for ${byteLength} bytes`);
		}
		scratchPtr = ptr;
		scratchCap = byteLength;
	}
	return scratchPtr;
}

function extractResults(vec) {
	const out = [];
	const n = vec.size();
	for (let i = 0; i < n; i++) {
		const r = vec.get(i);
		out.push({
			format: r.format,
			text: r.text,
			bytes: r.bytes,
			error: r.error,
			position: r.position,
			symbologyIdentifier: r.symbologyIdentifier,
		});
	}
	vec.delete();
	return out;
}

function normalizeOptions(options = {}) {
	return { ...DEFAULT_READER_OPTIONS, ...options };
}

/**
 * Decode barcodes from raw pixel buffer (channels: 1 = Grayscale/Lum, 3 = RGB, 4 = RGBA).
 */
export async function readBarcodesFromBuffer(pixels, width, height, channels = 1, options = {}) {
	const u8 = toUint8Array(pixels, "pixels");
	if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
		throw new RangeError(`Invalid image dimensions: width=${width}, height=${height}`);
	}
	if (channels !== 1 && channels !== 3 && channels !== 4) {
		throw new RangeError(`Unsupported channel count: ${channels} (expected 1, 3, or 4)`);
	}
	const expectedBytes = width * height * channels;
	if (!Number.isSafeInteger(expectedBytes) || u8.byteLength !== expectedBytes) {
		throw new RangeError(
			`pixels.byteLength (${u8.byteLength}) !== width*height*channels (${width}*${height}*${channels}=${expectedBytes})`
		);
	}
	const mod = await getZXingModule();
	const ptr = ensureBuffer(mod, u8.byteLength);
	mod.HEAPU8.set(u8, ptr);
	const vec = mod.readBarcodesFromBuffer(ptr, width, height, channels, normalizeOptions(options));
	return extractResults(vec);
}

/**
 * Decode barcodes from an encoded image file buffer (PNG / JPEG / BMP / GIF).
 */
export async function readBarcodesFromImage(imageBytes, options = {}) {
	const u8 = toUint8Array(imageBytes, "imageBytes");
	if (u8.byteLength === 0) {
		throw new RangeError("imageBytes must not be empty");
	}
	const mod = await getZXingModule();
	const ptr = ensureBuffer(mod, u8.byteLength);
	mod.HEAPU8.set(u8, ptr);
	const vec = mod.readBarcodesFromImageWithOptions(ptr, u8.byteLength, normalizeOptions(options));
	return extractResults(vec);
}

export async function disposeZXingBuffer() {
	if (scratchPtr && modulePromise) {
		const mod = await modulePromise;
		mod._free(scratchPtr);
		scratchPtr = 0;
		scratchCap = 0;
	}
}
