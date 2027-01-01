# Contributing

Bug reports and questions are welcome as [issues](https://github.com/victor-ci/DynamicsKit.jl/issues). For a bug, please
include a short script, the output of `versioninfo()` and the version of DynamicsKit.

## Set-up

```sh
git clone https://github.com/victor-ci/DynamicsKit.jl
cd DynamicsKit.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

`Manifest.toml` is not part of the repository. If Julia reports that the dependencies have changed, run
`julia --project=. -e 'using Pkg; Pkg.resolve()'`.

## Tests

```sh
julia --threads 4 --project=. -e 'using Pkg; Pkg.test()'
julia --threads 4 --project=. -e 'using Pkg; Pkg.test(test_args=["atlas"])'
```

The first command runs everything, the second only one target. `test/runtests.jl` lists the targets. Test numerical code
against an exact solution wherever one exists.

## Documentation

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --threads 4 --project=docs docs/make.jl
```

The result is in `docs/build`. The build runs the code of the pages. It fails if a link is broken or if a docstring is
not listed on a page in `docs/src/api`. The tests fail if an exported name has no docstring.

- A fact about one function, type or field belongs in its docstring. Advice across several functions belongs on a page
  in `docs/src`.
- Keep the code of a page short enough to run in about 15 seconds. Longer studies are scripts in `docs/examples`.

## Code

- Exported functions have a docstring. Internal names start with an underscore and have none.
- Write a comment only where the reason for the code is not clear from the code itself.
- Lines have at most 120 characters.
- Equations of a map return an `SVector`. Equations of a flow write into their first argument, and they must not change
  any memory that several threads share.

A new built-in system needs a constructor in `src/systems`, an export in `src/DynamicsKit.jl`, tests in
`test/test_systems.jl`, and a line in `docs/src/systems.md` and in the list of systems in `docs/src/api/systems.md`.

## Releases

1. Merge a pull request that raises `version` in `Project.toml`.
2. Run the workflow *Register* with this version. It runs the tests and asks JuliaRegistrator to register the package.
   Release notes of a breaking version must contain the word "breaking", for example in a heading "Breaking changes".
3. After the registration, TagBot creates the tag and the GitHub release, Zenodo archives it, and the documentation of
   the version is published.
