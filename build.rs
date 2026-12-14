// Compiles shaders/*.{vert,frag} to SPIR-V with glslang (GLSLANG, default
// "glslang"), optimises and validates them with spirv-opt/spirv-val when those
// are on PATH. The binary embeds the result (src/gpu.rs, include_bytes!).
// scene.frag is built twice: as is, and with NO_RT (no ray queries) as
// scene_nort.frag.spv for GPUs and laptops that go without ray tracing, and
// with ROSE_PASS as roses.frag.spv (the roses alive this frame, once a
// frame) and FIELD_PASS as fields.frag.spv (slow fields at 1/8 resolution).
use std::{env, fs, path::PathBuf, process::Command};

fn run(cmd: &mut Command) {
    let status = cmd.status().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    assert!(status.success(), "{cmd:?} failed");
}

fn have(tool: &str) -> bool {
    Command::new(tool).arg("--version").output().is_ok_and(|o| o.status.success())
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let glslang = env::var("GLSLANG").unwrap_or_else(|_| "glslang".into());
    let tools = have("spirv-opt") && have("spirv-val");
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLANG");
    let mut jobs: Vec<(PathBuf, String, Vec<&str>)> = Vec::new();
    for entry in fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else { continue };
        if !matches!(ext, "vert" | "frag" | "comp") {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap().to_string();
        if name == "scene.frag" {
            jobs.push((path.clone(), "scene_sky.frag".into(), vec!["-DSKY_PASS"]));
            jobs.push((path.clone(), "scene_sea.frag".into(), vec!["-DSEA_PASS"]));
            jobs.push((path.clone(), "scene_sea_nort.frag".into(), vec!["-DSEA_PASS", "-DNO_RT"]));
            jobs.push((path.clone(), "scene_roses.frag".into(), vec!["-DROSE_OVERLAY"]));
            jobs.push((path.clone(), "fields.frag".into(), vec!["-DFIELD_PASS"]));
            continue;
        }
        if name == "composite.frag" {
            jobs.push((path.clone(), "composite_mrt.frag".into(), vec!["-DTRAIL_MRT"]));
        }
        jobs.push((path, name, vec![]));
    }
    for (path, name, defines) in jobs {
        let spv = out.join(format!("{name}.spv"));
        run(Command::new(&glslang)
            .args(["-V", "--target-env", "vulkan1.4", "-Ishaders", "-g0"])
            .args(&defines)
            .arg("-o")
            .arg(&spv)
            .arg(&path));
        if tools {
            run(Command::new("spirv-opt").arg("-O").arg(&spv).arg("-o").arg(&spv));
            run(Command::new("spirv-val").arg("--target-env").arg("vulkan1.4").arg(&spv));
        }
    }
}
