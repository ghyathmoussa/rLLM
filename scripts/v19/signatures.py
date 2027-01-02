"""Check the 55 exported Rust/CUDA FFI signatures without a GPU."""
from pathlib import Path
import re


def check():
    source = Path(__file__).resolve().parents[2] / "crates/rllm-kernels/src"
    rust, cuda = {}, {}
    def clean(text):
        return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    def rust_type(value):
        return value.replace("std::ffi::", "").replace("c_void", "void").replace("c_int", "i32")
    def cuda_type(value):
        value = value.strip()
        if value.endswith("*"):
            base = value[:-1].strip()
            if base.startswith("const "):
                return "*const " + cuda_type(base[6:])
            return "*mut " + cuda_type(base)
        return {"__half":"u16", "uint16_t":"u16", "uint32_t":"u32", "uint8_t":"u8",
                "int32_t":"i32", "int64_t":"i64", "int8_t":"i8", "float":"f32",
                "cudaStream_t":"usize", "uintptr_t":"usize", "void":"void"}[value]
    for path in source.rglob("*.rs"):
        for name,args,result in re.findall(r"pub fn (rllm_\w+)\s*\((.*?)\)\s*->\s*(\w+)\s*;", clean(path.read_text()), re.S):
            rust[name] = [rust_type(a.split(":",1)[1].strip()) for a in args.split(",") if a.strip()] + [rust_type(result)]
    for path in (source / "cuda").glob("*.cu"):
        for result,name,args in re.findall(r"(int32_t|int|void|float)\s+(rllm_\w+)\s*\(([^()]*)\)\s*\{", clean(path.read_text()), re.S):
            cuda[name] = [cuda_type(re.sub(r"\s*\b\w+\s*$", "", a.strip())) for a in args.split(",") if a.strip()] + [cuda_type(result)]
    assert len(rust) == 55, f"expected 55 FFI signatures, found {len(rust)}"
    assert rust.keys() == cuda.keys(), f"unmatched names: {rust.keys() ^ cuda.keys()}"
    for name,signature in rust.items():
        assert signature == cuda[name], f"{name}: Rust {signature}, CUDA {cuda[name]}"
    print("55/55 Rust-to-CUDA function signatures match")


if __name__ == "__main__":
    check()
