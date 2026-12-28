"""
    save_result(filepath::String, result)

Save a result to a JLD2 file and create its folder if necessary.
"""
function save_result(filepath::String, result)
    dir = dirname(filepath)
    !isempty(dir) && !isdir(dir) && mkpath(dir)
    jldsave(filepath; result=result)
end

"""
    load_result(filepath::String)

Load a result written by `save_result`.
"""
function load_result(filepath::String)
    JLD2.load(filepath, "result")
end


_library_version() = string(pkgversion(@__MODULE__))
