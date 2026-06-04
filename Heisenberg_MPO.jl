using LinearAlgebra

# function compute_H_Rep(a,b,A,B,C,D)
#     if (a,b) == (1,1) || (a,b) == (3,3)
#         if A == C && B == C && abs(A - B) == 1
#             return reshape([1.0],(1,1,1,1))
#         end
#     end
#     if (a,b) == (1,2)
#         if A == C && abs(A - D) == 1
#             return reshape([calcF(A,2,3,D,B,2)],(1,1,1,1))
#         end
#     end
#     if (a,b) == (2,3)
#         if B == D && (B - C) == 1
#             return reshape(calcF(A,2,3,B,C,2),(1,1,1,1))
#         end
#     end
# end

# function compute_H_Rep(A,B,C,D)
#     H_Rep = zeros(3, 3, 1, 1)

#     if A == C && B == C && abs(A - B) == 1
#         H_Rep[1, 1, 1, 1] = 1.0
#         H_Rep[3, 3, 1, 1] = 1.0
#     end

#     if A == C && abs(A - D) == 1
#         H_Rep[1, 2, 1, 1] = calcF(A,2,3,D,B,2)
#     end

#     if B == D && (B - C) == 1
#         H_Rep[2, 3, 1, 1] = calcF(A,2,3,B,C,2)
#     end
#     return H_Rep
# end

function compute_H_Rep(A,B,C,D)
    H_Rep = zeros(3, 3, 1, 1)
        if A == C && B == C && abs(A - B) == 1
            H_Rep[1, 1, 1, 1] = 1.0
             H_Rep[3, 3, 1, 1] = 1.0
        end
        if A == C && abs(A - D) == 1
             H_Rep[1, 2, 1, 1] = calcF(A,2,3,D,B,2)
        end
        if B == D && (B - C) == 1
            H_Rep[2, 3, 1, 1] = calcF(A,3,2,B,C,2)
        end
    return H_Rep
end

# function compute_H_Vec(a,b,A,B,C,D)
#     if (a,b) == (1,1) || (a,b) == (3,3)
#         return reshape(Matrix{Float64}(I, 2, 2),(1,2,2,1))
#     end
#     if (a,b) == (1,2)
#         temp = zeros(1,2,2,3)
#         for i in 1:2, j in 1:2, k in 1:3
#             temp[1,i,j,k] = calcW(2,3,2,i,k,j)
#         end
#         return temp
#     end
#     if (a,b) == (2,3)
#         temp = zeros(3,2,2,1)
#         for i in 1:2, j in 1:2, k in 1:3
#             temp[k,i,j,1] = calcW(3,2,2,k,j,i)
#         end
#         return temp
#     end
# end

function compute_H_Vec(A,B,C,D)
    H_Vec = zeros(5, 5, 2, 2)

    H_Vec[1, 1, :, :] = Matrix{Float64}(I, 2, 2)
    H_Vec[5, 5, :, :] = Matrix{Float64}(I, 2, 2)

    for i in 1:2, j in 1:2, k in 1:3
        H_Vec[1, 1+k, i, j] = calcW(2,3,2,i,k,j)    
    end

    for i in 1:2, j in 1:2, k in 1:3
        H_Vec[1+k, 5, i, j] = calcW(3,2,2,k,j,i)     
    end
    return H_Vec
end

function calcF(a, b, c, d, e, f)
    a = (a - 1) / 2
    b = (b - 1) / 2
    c = (c - 1) / 2
    d = (d - 1) / 2
    e = (e - 1) / 2
    f = (f - 1) / 2

    if !(e in abs(a - b):(a + b)) || !(f in abs(b - c):(b + c)) ||
       !(d in abs(e - c):(e + c)) || !(d in abs(a - f):(a + f))
        return 0.0
    end

    output = (-1)^(a + b + c + d) *
             Delta(a, b, e) * Delta(c, d, e) *
             Delta(b, c, f) * Delta(a, d, f) *
             sqrt(2e + 1) * sqrt(2f + 1)

    total = 0.0

    lower = ceil(max(a + b + e, c + d + e, b + c + f, a + d + f))
    upper = floor(min(a + b + c + d, a + c + e + f, b + d + e + f))

    if output != 0
        for n in lower:upper
            total += (-1)^n * factorial(Int(n + 1)) /
                     factorial(Int(a + b + c + d - n)) /
                     factorial(Int(a + c + e + f - n)) /
                     factorial(Int(b + d + e + f - n)) /
                     factorial(Int(n - a - b - e)) /
                     factorial(Int(n - c - d - e)) /
                     factorial(Int(n - b - c - f)) /
                     factorial(Int(n - a - d - f))
        end
    end

    return output * total
end

function calcW(a, b, c, k, l, m)
    if k > a || l > b || m > c
        return 0.0
    end

    a = (a - 1) / 2
    b = (b - 1) / 2
    c = (c - 1) / 2
    k = mlabel(a, k)
    l = mlabel(b, l)
    m = mlabel(c, m)

    if k + l - m != 0
        return 0.0
    end

    if !(c in abs(a - b):(a + b))
        return 0.0
    end

    output = Delta(a, b, c) *
             sqrt(factorial(Int(a - k))) * sqrt(factorial(Int(a + k))) *
             sqrt(factorial(Int(b - l))) * sqrt(factorial(Int(b + l))) *
             sqrt(factorial(Int(c - m))) * sqrt(factorial(Int(c + m))) *
             sqrt(2c + 1)

    total = 0.0

    lower = ceil(max(0.0, -(c - b + k), -(c - a - l)))
    upper = floor(min(a + b - c, a - k, b + l))

    if output != 0
        for n in lower:upper
            total += (-1)^n /
                     factorial(Int(n)) /
                     factorial(Int(a - k - n)) /
                     factorial(Int(b + l - n)) /
                     factorial(Int(a + b - c - n)) /
                     factorial(Int(c - b + k + n)) /
                     factorial(Int(c - a - l + n))
        end
    end

    return output * total
end

function Delta(a, b, c)
    if (a > b + c || b > a + c || c > a + b || mod(a + b + c, 1) != 0)
        return 0.0
    else
        return sqrt(factorial(Int(a + b - c))) *
               sqrt(factorial(Int(a - b + c))) *
               sqrt(factorial(Int(-a + b + c))) /
               sqrt(factorial(Int(a + b + c + 1)))
    end
end

function  mlabel(j,m)
    temp = -j:j
    return temp[m]
end