"""Level 3: Python AMDGCN (gfx90a / CDNA2) Assembly Builder & Codegen Core.

Emits clean .s assembly with exact .amdhsa_kernel descriptors & YAML .amdgpu_metadata,
assembles via clang++ -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx90a + ld.lld -shared,
and exposes a zero-overhead ctypes hipModuleLoad / hipModuleLaunchKernel runner!
"""
import ctypes, os, struct, subprocess, tempfile


LLVM_BIN = "/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib/llvm/bin"


class AsmBuilder:
    def __init__(self, name: str, vgpr_count: int, agpr_count: int, sgpr_count: int,
                 lds_bytes: int, max_flat_wg: int, args: list[tuple[str, int, str]],
                 wg_id_x: int = 1, wg_id_y: int = 0, wg_id_z: int = 0):
        self.name = name
        # gfx90a accum_offset MUST be multiple of 4 and >= max(4, align4(vgpr_count))
        self.accum_offset = max(4, ((vgpr_count + 3) // 4) * 4)
        self.vgpr_count = self.accum_offset + ((agpr_count + 3) // 4) * 4 if agpr_count > 0 else self.accum_offset
        self.agpr_count = agpr_count
        self.sgpr_count = max(16, ((sgpr_count + 7) // 8) * 8)
        self.lds_bytes = lds_bytes
        self.max_flat_wg = max_flat_wg
        self.args = args  # list of (name, size_bytes, kind: 'global_buffer'|'by_value')
        self.wg_id_x = wg_id_x
        self.wg_id_y = wg_id_y
        self.wg_id_z = wg_id_z
        self.lines: list[str] = []

    def emit(self, inst: str):
        self.lines.append(f"    {inst}")

    def label(self, lbl: str):
        self.lines.append(f"{lbl}:")

    def comment(self, txt: str):
        self.lines.append(f"    ; {txt}")

    def build(self) -> str:
        # Compute aligned kernarg layout
        off = 0
        arg_yaml = []
        for aname, sz, kind in self.args:
            align = 8 if sz >= 8 else 4
            off = ((off + align - 1) // align) * align
            entry = [
                f"      - .offset: {off}",
                f"        .size: {sz}",
                f"        .value_kind: {kind}",
            ]
            if kind == "global_buffer":
                entry.append("        .address_space: global")
            arg_yaml.append("\n".join(entry))
            off += sz
        kernarg_size = ((off + 7) // 8) * 8

        body = "\n".join(self.lines)
        return f""".text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.globl {self.name}
.p2align 8
.type {self.name},@function
{self.name}:
{body}
.Lfunc_end_{self.name}:
    .size {self.name}, .Lfunc_end_{self.name}-{self.name}

.rodata
.p2align 6
.amdhsa_kernel {self.name}
    .amdhsa_group_segment_fixed_size {self.lds_bytes}
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size {kernarg_size}
    .amdhsa_user_sgpr_count 6
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x {self.wg_id_x}
    .amdhsa_system_sgpr_workgroup_id_y {self.wg_id_y}
    .amdhsa_system_sgpr_workgroup_id_z {self.wg_id_z}
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr {self.vgpr_count}
    .amdhsa_next_free_sgpr {self.sgpr_count}
    .amdhsa_accum_offset {self.accum_offset}
    .amdhsa_reserve_vcc 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
{chr(10).join(arg_yaml)}
    .group_segment_fixed_size: {self.lds_bytes}
    .kernarg_segment_align: 8
    .kernarg_segment_size: {kernarg_size}
    .max_flat_workgroup_size: {self.max_flat_wg}
    .name: {self.name}
    .private_segment_fixed_size: 0
    .sgpr_count: {self.sgpr_count}
    .symbol: {self.name}.kd
    .vgpr_count: {self.vgpr_count}
    .agpr_count: {self.agpr_count}
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
"""


def assemble_hsaco(asm_src: str, out_hsaco: str, save_s: str | None = None) -> str:
    s_path = save_s or (out_hsaco + ".s")
    o_path = out_hsaco + ".o"
    with open(s_path, "w") as f:
        f.write(asm_src)
    clang = os.path.join(LLVM_BIN, "clang++")
    lld = os.path.join(LLVM_BIN, "ld.lld")
    subprocess.check_call([clang, "-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx90a", "-c", s_path, "-o", o_path])
    subprocess.check_call([lld, "-shared", o_path, "-o", out_hsaco])
    try:
        os.remove(o_path)
    except OSError:
        pass
    return out_hsaco


class HsacoKernel:
    _hip = None

    def __init__(self, hsaco_path: str, func_name: str):
        if HsacoKernel._hip is None:
            HsacoKernel._hip = ctypes.CDLL("libamdhip64.so")
        self.mod = ctypes.c_void_p()
        self.fn = ctypes.c_void_p()
        rc = self._hip.hipModuleLoad(ctypes.byref(self.mod), hsaco_path.encode())
        assert rc == 0, f"hipModuleLoad failed rc={rc} on {hsaco_path}"
        rc = self._hip.hipModuleGetFunction(ctypes.byref(self.fn), self.mod, func_name.encode())
        assert rc == 0, f"hipModuleGetFunction failed rc={rc} for {func_name}"

    def launch(self, grid: tuple[int, int, int], block: tuple[int, int, int],
               packed_args: bytes, stream_ptr: int, shared_bytes: int = 0):
        buf = ctypes.create_string_buffer(packed_args)
        sz = ctypes.c_size_t(len(packed_args))
        cfg = (ctypes.c_void_p * 5)(
            ctypes.c_void_p(1), ctypes.cast(buf, ctypes.c_void_p),
            ctypes.c_void_p(2), ctypes.cast(ctypes.byref(sz), ctypes.c_void_p),
            ctypes.c_void_p(3),
        )
        rc = self._hip.hipModuleLaunchKernel(
            self.fn,
            int(grid[0]), int(grid[1]), int(grid[2]),
            int(block[0]), int(block[1]), int(block[2]),
            int(shared_bytes), ctypes.c_void_p(stream_ptr), None, cfg,
        )
        assert rc == 0, f"hipModuleLaunchKernel failed rc={rc}"
