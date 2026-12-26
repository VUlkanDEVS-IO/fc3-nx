#pragma once

#include <charconv>
#include <type_traits>

#include <fast_float/fast_float.h>

namespace rex::string::detail {

template <typename T>
inline fast_float::from_chars_result portable_float_from_chars(const char* first,
                                                                const char* last,
                                                                T& value) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  // Preserve std::from_chars' unchanged-output guarantee on every error.
  T parsed = value;
  auto result = fast_float::from_chars(first, last, parsed, fast_float::chars_format::general);
  if (result.ec == std::errc()) {
    value = parsed;
  }
  return result;
}

}  // namespace rex::string::detail
