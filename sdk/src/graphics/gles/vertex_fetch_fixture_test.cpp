#include <rex/graphics/pipeline/shader/spirv.h>
#include <rex/string/buffer.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <unordered_map>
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
  if (bytes.size() != 9 * sizeof(uint32_t)) {
    std::fprintf(stderr, "fixture must contain exactly nine Xenos dwords, got %zu bytes\n",
                 bytes.size());
    return 12;
  }
  std::vector<uint32_t> words(9);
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
  if (bindings.size() != 1 || bindings[0].attributes.size() != 2) {
    std::fprintf(stderr, "expected one vertex binding with one attribute\n");
    return 14;
  }
  const auto& full = bindings[0].attributes[0].fetch_instr;
  const auto& mini = bindings[0].attributes[1].fetch_instr;
  const auto& index = full.operands[0];
  if (full.instruction_index != 1 || full.is_mini_fetch ||
      full.result.storage_target != rex::graphics::InstructionStorageTarget::kRegister ||
      full.result.storage_index != 1 ||
      full.attributes.data_format != rex::graphics::xenos::VertexFormat::k_8_8_8_8 ||
      full.attributes.stride != 4 || full.attributes.offset != 0 ||
      index.storage_source != rex::graphics::InstructionStorageSource::kRegister ||
      index.storage_index != 0 ||
      index.storage_addressing_mode !=
          rex::graphics::InstructionStorageAddressingMode::kAbsolute ||
      index.component_count != 1 ||
      index.GetComponent(0) != rex::graphics::SwizzleSource::kX ||
      mini.instruction_index != 2 || !mini.is_mini_fetch ||
      mini.result.storage_index != 2 ||
      mini.attributes.data_format != rex::graphics::xenos::VertexFormat::k_8_8_8_8 ||
      mini.attributes.stride != 4 || mini.attributes.offset != 1 ||
      mini.operands[0].storage_index != 0 ||
      mini.operands[1].storage_index != 0) {
    std::fprintf(stderr, "parsed Xenos vfetch_full/vfetch_mini metadata did not match fixture contract\\n");
    return 15;
  }

  rex::graphics::SpirvShaderTranslator::Modification modification;
  modification.vertex.gles_vertex_fetch_attributes = 1;
  auto* translation = shader.GetOrCreateTranslation(modification.value);
  rex::graphics::SpirvShaderTranslator translator(
      rex::graphics::SpirvShaderTranslator::Features(false), false, false, false);
  if (!translation || !translator.TranslateAnalyzedShader(*translation)) {
    std::fprintf(stderr, "Xenos full/mini fixture failed GLES-input SPIR-V translation\\n");
    return 16;
  }
  const auto& binary = translation->translated_binary();
  if (binary.size() < 5 * sizeof(uint32_t) || binary.size() % sizeof(uint32_t)) {
    std::fprintf(stderr, "translator produced malformed SPIR-V\\n");
    return 17;
  }
  std::vector<uint32_t> spirv(binary.size() / sizeof(uint32_t));
  std::memcpy(spirv.data(), binary.data(), binary.size());
  std::unordered_map<uint32_t, uint32_t> input_storage;
  std::unordered_map<uint32_t, uint32_t> input_locations;
  for (size_t cursor = 5; cursor < spirv.size();) {
    const uint32_t instruction = spirv[cursor];
    const uint32_t word_count = instruction >> 16;
    const uint32_t opcode = instruction & 0xFFFFu;
    if (!word_count || cursor + word_count > spirv.size()) {
      std::fprintf(stderr, "malformed SPIR-V instruction while checking GLES inputs\\n");
      return 18;
    }
    if (opcode == 59 && word_count >= 4) {  // OpVariable
      input_storage[spirv[cursor + 2]] = spirv[cursor + 3];
    } else if (opcode == 71 && word_count >= 4 && spirv[cursor + 2] == 30) {  // Location
      input_locations[spirv[cursor + 1]] = spirv[cursor + 3];
    }
    cursor += word_count;
  }
  bool location_zero = false;
  bool location_one = false;
  uint32_t input_count = 0;
  for (const auto& [id, storage] : input_storage) {
    if (storage != 1) continue;  // Input storage class
    const auto location = input_locations.find(id);
    if (location == input_locations.end()) continue;
    ++input_count;
    location_zero |= location->second == 0;
    location_one |= location->second == 1;
  }
  if (input_count != 2 || !location_zero || !location_one) {
    std::fprintf(stderr, "SPIR-V did not expose exactly two GLES vertex inputs at locations 0 and 1\\n");
    return 19;
  }

  std::fprintf(stdout,
               "Xenos microcode fixture parsed and translated: vfetch_full + vfetch_mini "
               "became GLES float4 inputs at locations 0 and 1\\n");
  return 0;
}
