# [Results as JSON values](@id api-json)

Each `serialize_*` function turns a result into dictionaries, vectors, numbers and strings that any JSON package can
write, and `deserialize_*` restores the result. To keep results for later use in Julia, [`save_result`](@ref) is simpler.

```@autodocs
Modules = [DynamicsKit]
Private = false
Filter = f -> occursin("serialize", string(nameof(f)))
```
