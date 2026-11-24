#pragma once

#include <cstddef>
#include <limits>
#include <new>

namespace enkf {

// Cache line size on the x86-64 laptop and Lonestar6 targets.
inline constexpr std::size_t cache_line_bytes = 64;

template <class T>
struct CacheAlignedAllocator {
    using value_type = T;
    static constexpr auto alignment = std::align_val_t{cache_line_bytes};
    static_assert(alignof(T) <= cache_line_bytes);

    CacheAlignedAllocator() = default;
    template <class U>
    CacheAlignedAllocator(const CacheAlignedAllocator<U>&) noexcept {}

    T* allocate(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::bad_array_new_length{};
        return static_cast<T*>(::operator new(count * sizeof(T), alignment));
    }

    void deallocate(T* ptr, std::size_t) noexcept { ::operator delete(ptr, alignment); }

    template <class U>
    bool operator==(const CacheAlignedAllocator<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const CacheAlignedAllocator<U>&) const noexcept { return false; }
};

}  // namespace enkf
