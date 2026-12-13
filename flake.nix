{
  description = "ame: a live wallpaper for Wayland, anime line art seen with HPPD (Rust, Vulkan 1.4)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      forAll =
        f:
        nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" ] (
          system: f nixpkgs.legacyPackages.${system}
        );
    in
    {
      packages = forAll (pkgs: {
        default = pkgs.callPackage ./package.nix { };
      });

      # Real frames rendered on lavapipe (Mesa's CPU Vulkan driver).
      checks = forAll (pkgs: {
        frames = self.packages.${pkgs.stdenv.hostPlatform.system}.default.tests.frames;
      });

      # `nix develop`, then `cargo build --release`; the binary finds the
      # system's Vulkan driver through /run/opengl-driver.
      devShells = forAll (pkgs: {
        default = pkgs.mkShell {
          inputsFrom = [ self.packages.${pkgs.stdenv.hostPlatform.system}.default ];
          packages = [ pkgs.cargo pkgs.rustc pkgs.clippy pkgs.rustfmt ];
          GLSLANG = "${pkgs.glslang}/bin/glslang";
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader pkgs.wayland ];
        };
      });
    };
}
