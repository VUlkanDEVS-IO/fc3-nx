#include <rex/graphics/pipeline/shader/spirv.h>
#include <rex/string/buffer.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

extern "C" __attribute__((visibility("default"))) int
rexgpu_xenos_vertex_fetch_fixture_test(const char* fixture_path) {
  if (!fixture_path) {
    std::fprintf(stderr, "fixture path is null\n");
    return 10;
  }
  std::ifstream file(fixture_path, std::ios::binary);
  if (!file) {
    std::fprintf(stderr, "cannot open Xenos microcode fixture: %s\n", fixture_path);
    return 11;
  }
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                             std::istreambuf_iterator<char>());
  if (bytes.size() != 6 * sizeof(uint32_t)) {
    std::fprintf(stderr, "fixture must contain exactly six Xenos dwords, got %zu bytes\n",
                 bytes.size());
    return 12;
  }
  std::vector<uint32_t> words(6);
  for (size_t i = 0; i < words.size(); ++i) {
    const uint8_t* p = bytes.data() + i * 4;
    words[i] = uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
               (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
  }

  rex::graphics::SpirvShader shader(rex::graphics::xenos::ShaderType::kVertex, 0,
                                    words.data(), words.size(), std::endian::little);
  rex::string::StringBuffer disassembly;
  shader.AnalyzeUcode(disassembly);

  if (!shader.vertex_fetch_attributes_supported()) {
    std::fprintf(stderr, "fixture was not accepted by the direct-r0.x vertex-fetch analyzer\n");
    std::fprintf(stderr, "%s\n", shader.ucode_disassembly().c_str());
    return 13;
  }
  const auto& bindings = shader.vertex_bindings();
  if (bindings.size() != 1 || bindings[0].attributes.size() != 1) {
    std::fprintf(stderr, "expected one vertex binding with one attribute\n");
    return 14;
  }
  const auto& fetch = bindings[0].attributes[0].fetch_instr;
  const auto& index = fetch.operands[0];
  if (fetch.instruction_index != 1 ||
      fetch.result.storage_target != rex::graphics::InstructionStorageTarget::kRegister ||
      fetch.result.storage_index != 1 ||
      fetch.attributes.data_format != rex::graphics::xenos::VertexFormat::k_8_8_8_8 ||
      fetch.attributes.stride != 4 || fetch.attributes.offset != 0 ||
      index.storage_source != rex::graphics::InstructionStorageSource::kRegister ||
      index.storage_index != 0 ||
      index.storage_addressing_mode !=
          rex::graphics::InstructionStorageAddressingMode::kAbsolute ||
      index.component_count != 1 ||
      index.GetComponent(0) != rex::graphics::SwizzleSource::kX) {
    std::fprintf(stderr, "parsed Xenos vfetch metadata did not match the fixture contract\n");
    return 15;
  }

  std::fprintf(stdout,
               "Xenos microcode fixture parsed: vfetch_full r1.xyzw, r0.x, vf0; "
               "direct vertex-index lowering is supported\n");
  return 0;
}
