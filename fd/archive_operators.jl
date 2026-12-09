# Sorted projection discards only pairs that cannot be within the original
# Euclidean tolerance. Check all preceding rows, including duplicates.
function distinct_indices(archive)
    n = length(archive)
    m = length(first(archive).f)
    axis = argmax([maximum(p.f[j] for p in archive) - minimum(p.f[j] for p in archive) for j in 1:m])
    projected = [p.f[axis] for p in archive]
    order = sortperm(projected)
    duplicate = falses(n)
    tol = 1e-24
    for k in eachindex(order)
        i = order[k]
        j = k - 1
        while j >= 1 && projected[i] - projected[order[j]] <= tol
            previous = order[j]
            if previous < i && norm(archive[i].f - archive[previous].f) < tol
                duplicate[i] = true
                break
            end
            j -= 1
        end
        duplicate[i] && continue
        j = k + 1
        while j <= n && projected[order[j]] - projected[i] <= tol
            previous = order[j]
            if previous < i && norm(archive[i].f - archive[previous].f) < tol
                duplicate[i] = true
                break
            end
            j += 1
        end
    end
    return findall(!, duplicate)
end

# Exact dominated volume for minimization. Integrate 1D or 2D cross sections
# along the first objective. Equal-coordinate and dominated points can occur.
function sweep_hypervolume(front, ref)
    points = filter(f -> all(f[j] < ref[j] for j in eachindex(ref)), front)
    isempty(points) && return 0.0
    sort!(points; by=first)
    if length(ref) == 2
        best = ref[2]
        total = 0.0
        for i in eachindex(points)
            p = points[i]
            best = min(best, p[2])
            next_x = i == length(points) ? ref[1] : points[i+1][1]
            total += (next_x - p[1]) * (ref[2] - best)
        end
        return total
    end
    length(ref) == 3 || error("This monitor supports two or three objectives")
    y = sort!(unique([p[2] for p in points]))
    active = falses(length(y))
    z = fill(ref[3], length(y))
    area = 0.0
    total = 0.0
    for i in eachindex(points)
        p = points[i]
        rank = searchsortedfirst(y, p[2])
        predecessor = findprev(active, rank)
        height = predecessor === nothing ? ref[3] : z[predecessor]
        if p[3] < height
            cursor = p[2]
            k = rank == length(y) ? nothing : findnext(active, rank + 1)
            while k !== nothing && z[k] > p[3]
                area += (y[k] - cursor) * (height - p[3])
                cursor, height = y[k], z[k]
                active[k] = false
                k = k == length(y) ? nothing : findnext(active, k + 1)
            end
            stop = k === nothing ? ref[2] : y[k]
            area += (stop - cursor) * (height - p[3])
            active[rank], z[rank] = true, p[3]
        end
        next_x = i == length(points) ? ref[1] : points[i+1][1]
        total += (next_x - p[1]) * area
    end
    return total
end
