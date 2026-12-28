const DOCSTRING_HEADINGS = ["# Fields", "# Keyword arguments", "# Returns", "# Example", "# References"]
const ORIGIN_FIELDS = [:system_name, :param_name, :param_names, :params, :event_name, :library_version, :timestamp]

function docstring_faults(mod::Module)
    faults = String[]
    for (binding, docs) in Docs.meta(mod)
        name = binding.var
        name === nameof(mod) && continue
        if name ∉ names(mod)
            push!(faults, "$name: docstring on an internal name")
            continue
        end
        text = replace(join((join(d.text) for d in values(docs.docs)), "\n"), r"```.*?```"s => "")
        headings = [m.match for m in eachmatch(r"^#+ .*$"m, text)]
        append!(faults, ["$name: heading $h" for h in headings if h ∉ DOCSTRING_HEADINGS])
        issorted(indexin(intersect(headings, DOCSTRING_HEADINGS), DOCSTRING_HEADINGS)) ||
            push!(faults, "$name: order of headings")

        type = Base.unwrap_unionall(getfield(mod, name))
        type isa DataType && isstructtype(type) || continue
        section = match(r"^# Fields\n(.*?)(?=^# |\z)"ms, text)
        if section === nothing
            endswith(string(name), "Config") && push!(faults, "$name: no # Fields")
            continue
        end
        bullets = [m[1] for m in eachmatch(r"^- (`.*?`)(?=:)"ms, section[1])]
        listed = Symbol.([m[1] for b in bullets for m in eachmatch(r"`(\w+)[^`]*`", b)])
        append!(faults, ["$name: `$f` is not listed" for f in setdiff(fieldnames(type), listed, ORIGIN_FIELDS)])
        append!(faults, ["$name: `$f` is no field" for f in setdiff(listed, fieldnames(type))])
    end
    return faults
end

@testset "Package quality" begin
    # `persistent_tasks` precompiles the package again in a subprocess, which takes minutes and finds nothing in
    # a library that starts no background tasks.
    Aqua.test_all(DynamicsKit; ambiguities=false, persistent_tasks=false, undocumented_names=true)
    @test docstring_faults(DynamicsKit) == String[]
end
