{
  # An optional development shell for Nix users: it provides the same two tools as the README's
  # Quickstart, uv (Python) and elan (Lean), plus what they and check.sh call. The pins that
  # matter stay where they are: uv.lock and .python-version for Python, lean-toolchain and
  # lake-manifest.json for Lean. With direnv, `direnv allow` loads this shell on entering the repo.
  #
  # Then, as in the Quickstart:  uv sync && lake exe cache get && uv run pytest
  description = "Theorem-Driven Development: development shell with uv and elan";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (
        pkgs:
        let
          inherit (pkgs) lib stdenv;
          python = pkgs.python312;
        in
        {
          default = pkgs.mkShell {
            packages = [
              pkgs.uv
              python
              # elan from nixpkgs patches the Lean toolchains it downloads so that they run on NixOS.
              # It installs the version in lean-toolchain by itself.
              pkgs.elan
              # elan downloads Lean and Lake itself, outside Nix, so nothing declares what they run:
              # Lake calls `git` (to fetch Mathlib) and Mathlib's `lake exe cache get` calls `curl`,
              # each from PATH.
              pkgs.git
              pkgs.curl
              # Command-line utilities for the development shell
              pkgs.coreutils
              pkgs.diffutils
              pkgs.findutils
              pkgs.gawk
              pkgs.gnugrep
              pkgs.gnused
            ];

            # uv builds .venv on the Python above rather than downloading its own.
            UV_PYTHON = "${python}/bin/python3.12";
            UV_PYTHON_DOWNLOADS = "never";

            # Prebuilt wheels (torch, numpy, ...) expect libraries found in /usr/lib on other Linux
            # systems. /run/opengl-driver/lib holds the NVIDIA driver's libcuda on NixOS.
            LD_LIBRARY_PATH = lib.optionalString stdenv.hostPlatform.isLinux (
              lib.makeLibraryPath [
                stdenv.cc.cc.lib
                pkgs.zlib
              ]
              + ":/run/opengl-driver/lib"
            );
          };
        }
      );
    };
}
