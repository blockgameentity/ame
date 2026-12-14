# ame: the moon-over-the-sea HPPD live wallpaper (README.md). Rust + Vulkan
# 1.4 with hardware ray queries (ash from git: crates.io's ash stops at 1.3), GLSL compiled to SPIR-V
# here by glslang and checked by spirv-val; the binary embeds the SPIR-V.
{
  lib,
  rustPlatform,
  glslang,
  spirv-tools,
  pkg-config,
  wayland,
  vulkan-loader,
  mesa,
  pipewire,
  runCommand,
}:
let
  ame = rustPlatform.buildRustPackage {
    pname = "ame";
    version = "0.1.0";
    src = lib.fileset.toSource {
      root = ./.;
      fileset = lib.fileset.unions [
        ./Cargo.toml
        ./Cargo.lock
        ./build.rs
        ./src
        ./shaders
      ];
    };
    cargoLock = {
      lockFile = ./Cargo.lock;
      outputHashes."ash-0.38.0+1.4.352" = "sha256-DVvATt8K+LB598RgWrxv6rUt3cPAFJI3GtUmDHkxSb0=";
    };
    nativeBuildInputs = [
      glslang
      spirv-tools
      pkg-config
    ];
    buildInputs = [ wayland ];
    GLSLANG = "${glslang}/bin/glslang";
    # Music input (src/audio.rs).
    AME_PW_RECORD = "${pipewire}/bin/pw-record";
    # ash dlopens libvulkan.so.1 (ICDs come from /run/opengl-driver).
    postFixup = ''
      patchelf --add-rpath ${lib.makeLibraryPath [ vulkan-loader wayland ]} $out/bin/ame
    '';
    passthru.tests.frames = runCommand "ame-frames" { } ''
      # Real frames on lavapipe (Mesa's CPU Vulkan driver, which has ray queries).
      export VK_DRIVER_FILES=${mesa}/share/vulkan/icd.d/lvp_icd.x86_64.json HOME=$TMPDIR
      mkdir $out
      ${ame}/bin/ame render --gpu cpu --size 688x288 --t 1000 --warmup 0.2 --out $out/wide.png
      ${ame}/bin/ame render --gpu cpu --size 216x384 --t 1000 --warmup 0.2 --out $out/portrait.png
      # The laptop path: no ray tracing.
      ${ame}/bin/ame render --gpu cpu --size 688x288 --t 1000 --warmup 0.2 --rt off --out $out/wide-nort.png
    '';
    meta = {
      description = "Live wallpaper: a moon over a ray-traced night sea in anime line art, seen with HPPD";
      mainProgram = "ame";
    };
  };
in
ame
