// b128 public API: thin tail-call forwards to the runtime-dispatched ISA vtable
// and out-of-line shared scalar tail codecs.
#include "abpfor.h"
#include "detail/dispatch.h"

namespace abpfor::b128
{

// --- uint32_t single block ---
size_t encodeBlock(const uint32_t* in, uint8_t* out) { return detail::activeVTable().b128_encode_block_u32(in, out); }
size_t encodeBlockDelta0(const uint32_t* in, uint8_t* out, uint32_t start) { return detail::activeVTable().b128_encode_block_delta0_u32(in, out, start); }
size_t encodeBlockDelta1(const uint32_t* in, uint8_t* out, uint32_t start) { return detail::activeVTable().b128_encode_block_delta1_u32(in, out, start); }
size_t decodeBlock(const uint8_t* in, uint32_t* out) { return detail::activeVTable().b128_decode_block_u32(in, out); }
size_t decodeBlockDelta0(const uint8_t* in, uint32_t* out, uint32_t start) { return detail::activeVTable().b128_decode_block_delta0_u32(in, out, start); }
size_t decodeBlockDelta1(const uint8_t* in, uint32_t* out, uint32_t start) { return detail::activeVTable().b128_decode_block_delta1_u32(in, out, start); }

// --- uint64_t single block ---
size_t encodeBlock(const uint64_t* in, uint8_t* out) { return detail::activeVTable().b128_encode_block_u64(in, out); }
size_t encodeBlockDelta0(const uint64_t* in, uint8_t* out, uint64_t start) { return detail::activeVTable().b128_encode_block_delta0_u64(in, out, start); }
size_t encodeBlockDelta1(const uint64_t* in, uint8_t* out, uint64_t start) { return detail::activeVTable().b128_encode_block_delta1_u64(in, out, start); }
size_t decodeBlock(const uint8_t* in, uint64_t* out) { return detail::activeVTable().b128_decode_block_u64(in, out); }
size_t decodeBlockDelta0(const uint8_t* in, uint64_t* out, uint64_t start) { return detail::activeVTable().b128_decode_block_delta0_u64(in, out, start); }
size_t decodeBlockDelta1(const uint8_t* in, uint64_t* out, uint64_t start) { return detail::activeVTable().b128_decode_block_delta1_u64(in, out, start); }

// --- uint32_t stream ---
size_t encode(const uint32_t* in, unsigned n, uint8_t* out) { return detail::activeVTable().b128_encode_u32(in, n, out); }
size_t encodeDelta0(const uint32_t* in, unsigned n, uint8_t* out, uint32_t start) { return detail::activeVTable().b128_encode_delta0_u32(in, n, out, start); }
size_t encodeDelta1(const uint32_t* in, unsigned n, uint8_t* out, uint32_t start) { return detail::activeVTable().b128_encode_delta1_u32(in, n, out, start); }
size_t decode(const uint8_t* in, unsigned n, uint32_t* out) { return detail::activeVTable().b128_decode_u32(in, n, out); }
size_t decodeDelta0(const uint8_t* in, unsigned n, uint32_t* out, uint32_t start) { return detail::activeVTable().b128_decode_delta0_u32(in, n, out, start); }
size_t decodeDelta1(const uint8_t* in, unsigned n, uint32_t* out, uint32_t start) { return detail::activeVTable().b128_decode_delta1_u32(in, n, out, start); }

// --- uint64_t stream ---
size_t encode(const uint64_t* in, unsigned n, uint8_t* out) { return detail::activeVTable().b128_encode_u64(in, n, out); }
size_t encodeDelta0(const uint64_t* in, unsigned n, uint8_t* out, uint64_t start) { return detail::activeVTable().b128_encode_delta0_u64(in, n, out, start); }
size_t encodeDelta1(const uint64_t* in, unsigned n, uint8_t* out, uint64_t start) { return detail::activeVTable().b128_encode_delta1_u64(in, n, out, start); }
size_t decode(const uint8_t* in, unsigned n, uint64_t* out) { return detail::activeVTable().b128_decode_u64(in, n, out); }
size_t decodeDelta0(const uint8_t* in, unsigned n, uint64_t* out, uint64_t start) { return detail::activeVTable().b128_decode_delta0_u64(in, n, out, start); }
size_t decodeDelta1(const uint8_t* in, unsigned n, uint64_t* out, uint64_t start) { return detail::activeVTable().b128_decode_delta1_u64(in, n, out, start); }

// --- Tail (runtime-dispatched to ISA-tuned tail codec) ---
size_t encodeTail(const uint32_t* in, unsigned n, uint8_t* out) { return detail::activeVTable().tail_encode_u32(in, n, out); }
size_t encodeTailDelta0(const uint32_t* in, unsigned n, uint8_t* out, uint32_t start) { return detail::activeVTable().tail_encode_delta0_u32(in, n, out, start); }
size_t encodeTailDelta1(const uint32_t* in, unsigned n, uint8_t* out, uint32_t start) { return detail::activeVTable().tail_encode_delta1_u32(in, n, out, start); }
size_t decodeTail(const uint8_t* in, unsigned n, uint32_t* out) { return detail::activeVTable().tail_decode_u32(in, n, out); }
size_t decodeTailDelta0(const uint8_t* in, unsigned n, uint32_t* out, uint32_t carry) { return detail::activeVTable().tail_decode_delta0_u32(in, n, out, carry); }
size_t decodeTailDelta1(const uint8_t* in, unsigned n, uint32_t* out, uint32_t carry) { return detail::activeVTable().tail_decode_delta1_u32(in, n, out, carry); }

size_t encodeTail(const uint64_t* in, unsigned n, uint8_t* out) { return detail::activeVTable().tail_encode_u64(in, n, out); }
size_t encodeTailDelta0(const uint64_t* in, unsigned n, uint8_t* out, uint64_t start) { return detail::activeVTable().tail_encode_delta0_u64(in, n, out, start); }
size_t encodeTailDelta1(const uint64_t* in, unsigned n, uint8_t* out, uint64_t start) { return detail::activeVTable().tail_encode_delta1_u64(in, n, out, start); }
size_t decodeTail(const uint8_t* in, unsigned n, uint64_t* out) { return detail::activeVTable().tail_decode_u64(in, n, out); }
size_t decodeTailDelta0(const uint8_t* in, unsigned n, uint64_t* out, uint64_t carry) { return detail::activeVTable().tail_decode_delta0_u64(in, n, out, carry); }
size_t decodeTailDelta1(const uint8_t* in, unsigned n, uint64_t* out, uint64_t carry) { return detail::activeVTable().tail_decode_delta1_u64(in, n, out, carry); }

} // namespace abpfor::b128
