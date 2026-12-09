# Indirect Float64 sort used by NumPy 1.23.5, BSD-3-Clause.
# https://github.com/numpy/numpy/blob/v1.23.5/numpy/core/src/npysort/quicksort.cpp
# https://github.com/numpy/numpy/blob/v1.23.5/numpy/core/src/npysort/npysort_heapsort.h
# Preserve the permutation of ties. Julia's default sortperm is stable.
numpy_less(x, y) = x < y || (isnan(y) && !isnan(x))

function numpy_sift!(order, values, base, hole, last, item)
    child = 2hole
    while child <= last
        if child < last && numpy_less(values[order[base + child]], values[order[base + child + 1]])
            child += 1
        end
        numpy_less(values[item], values[order[base + child]]) || break
        order[base + hole] = order[base + child]
        hole, child = child, 2child
    end
    order[base + hole] = item
end

function numpy_argsort(values)
    order = collect(eachindex(values))
    n = length(order)
    n < 2 && return order
    stack = [(1, n, 2 * (8 * sizeof(n) - leading_zeros(n) - 1))]
    swap(i, j) = ((order[i], order[j]) = (order[j], order[i]))
    less(i, j) = numpy_less(values[order[i]], values[order[j]])
    while !isempty(stack)
        lo, hi, depth = pop!(stack)
        if depth < 0
            count, base = hi - lo + 1, lo - 1
            for j in (count ÷ 2):-1:1
                numpy_sift!(order, values, base, j, count, order[base + j])
            end
            for j in count:-1:2
                item = order[base + j]
                order[base + j] = order[lo]
                numpy_sift!(order, values, base, 1, j - 1, item)
            end
            continue
        end
        while hi - lo > 15
            mid = lo + (hi - lo) ÷ 2
            less(mid, lo) && swap(mid, lo)
            less(hi, mid) && swap(hi, mid)
            less(mid, lo) && swap(mid, lo)
            pivot = values[order[mid]]
            i, j = lo, hi - 1
            swap(mid, j)
            while true
                i += 1
                while numpy_less(values[order[i]], pivot)
                    i += 1
                end
                j -= 1
                while numpy_less(pivot, values[order[j]])
                    j -= 1
                end
                i >= j && break
                swap(i, j)
            end
            swap(i, hi - 1)
            depth -= 1
            if i - lo < hi - i
                push!(stack, (i + 1, hi, depth))
                hi = i - 1
            else
                push!(stack, (lo, i - 1, depth))
                lo = i + 1
            end
        end
        for i in (lo + 1):hi
            item, hole = order[i], i
            while hole > lo && numpy_less(values[item], values[order[hole - 1]])
                order[hole] = order[hole - 1]
                hole -= 1
            end
            order[hole] = item
        end
    end
    return order
end

function numpy_linear_quantile(values, q)
    sorted = sort(values)
    position = (length(sorted) - 1) * q
    lower = floor(Int, position)
    weight = position - lower
    a = sorted[lower + 1]
    b = sorted[min(lower + 2, length(sorted))]
    delta = b - a
    return weight < 0.5 ? a + delta * weight : b - delta * (1.0 - weight)
end
