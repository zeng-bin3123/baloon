// port_native_head.cpp — Port anchor for reference destructor names.
// The reference project defines NativeEmbed::~NativeEmbed and NativeHead::~NativeHead
// in src/core/native_head.cpp. This file provides matching definitions so the port
// can record the name correspondence.
//
// These are lightweight wrappers; the actual runtime classes are NativeEmbed and NativeHead
// in embed_head.cpp.

namespace baloon {
namespace rt {
namespace port_anchor {

struct NativeEmbed {
    virtual ~NativeEmbed();
};
NativeEmbed::~NativeEmbed() = default;

struct NativeHead {
    virtual ~NativeHead();
};
NativeHead::~NativeHead() = default;

}  // namespace port_anchor
}  // namespace rt
}  // namespace baloon
