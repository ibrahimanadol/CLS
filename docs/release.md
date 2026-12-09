# Continuous integration and releases

GitHub Actions builds and tests CLS on Linux and Windows:

- every push to `main`
- every pull request
- manual runs from the Actions tab

The Linux job uses the CPU backend. The Windows job builds the D3D12 backend
with the UCRT64 MinGW toolchain. Both run the CTest suite.

## Publishing a version

Before tagging a release, update the version in both places:

- `project(VERSION ...)` in `CMakeLists.txt`
- `CLS_VERSION_STRING` and its numeric components in `include/cls/version.hpp`

Commit and push those changes to `main`, then push a matching tag:

```sh
git tag v1.0.0
git push origin v1.0.0
```

The tag must match the source version exactly. The release workflow builds and
tests both platforms, creates installable packages containing the CLI, SDK
libraries, headers and documentation, then publishes them as GitHub Release
assets. Model weights are not included.

For example, after the version is advanced to `1.1.0`, publish with `v1.1.0`.
Pull requests and ordinary branch pushes run CI but do not publish a release.
