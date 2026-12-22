using Test, TSVD, LinearAlgebra, SparseArrays

@testset "test tsvd with m = $m, n = $n, and p = $p" for
    (m, n, p) in ((10, 6, 0.8),
                  (6, 10, 0.8),
                  (10, 10, 0.8),
                  (100, 60, 0.1),
                  (60, 100, 0.1),
                  (100, 100, 0.1))

    mnp = round(Integer, m*n*p)

    for A in (randn(m, n),
              complex.(randn(m, n), randn(m, n)),
              sprandn(m, n, p),
              sparse(rand(1:m, mnp), rand(1:n, mnp), complex.(randn(mnp), randn(mnp)), m, n))

        Uf, sf, Vf = svd(Array(A))

        for k = 1:5
            U, s, V = TSVD.tsvd(A, k)
            @test norm(s - sf[1:k]) < sqrt(eps(real(eltype(A))))*mnp
            @test norm(abs.(U'Uf[:,1:k]) - I) < sqrt(eps(real(eltype(A))))*mnp
            @test norm(abs.(V'Vf[:,1:k]) - I) < sqrt(eps(real(eltype(A))))*mnp

            s, V = TSVD.tsvd2(A, k)
            # tmp = TSVD._teig(TSVD.AtA(A, randn(n)), k, debug = true)
            # @test norm(sqrt(reverse(tmp[1]))[1:k] - sf[1:k]) < sqrt(eps(real(eltype(A))))*mnp
            @test norm(s - sf[1:k]) < sqrt(eps(real(eltype(A))))*mnp
            @test norm(abs.(V'Vf[:,1:k]) - I) < sqrt(eps(real(eltype(A))))*mnp
        end
    end
end

@testset "Issue 9" begin
    data = rand(1:100, 50, 50)
    @test @inferred(TSVD.tsvd(data, 2))[2] ≈ svdvals(data)[1:2]
end

@testset "Issue 25. Degenerate basis" begin
  @test tsvd([1 0 ; 0 1], 1, initvec=[1.0; 0.0])[2] ≈ [1.0]
end

# Compare all of tsvd's output with the dense SVD
function test_against_svd(A, k; kwargs...)
    U, s, V = tsvd(A, k; kwargs...)
    tol = sqrt(eps(real(eltype(s))))*length(A)
    @test norm(s - svdvals(A)[1:k]) < tol
    @test norm(U'U - I) < tol
    @test norm(V'V - I) < tol
    @test norm(A*V - U*Diagonal(s)) < tol
    @test norm(A'U - V*Diagonal(s)) < tol
end

@testset "Issues 25 and 48. A Lanczos vector vanishes" begin
    # A single row, a single column, and the matrix of issue 48.
    # The second Lanczos vector is zero for these start vectors.
    @test tsvd([3.0 4.0], initvec=[1.0])[2] ≈ [5.0]
    @test tsvd(reshape([3.0, 4.0], 2, 1), initvec=[1.0, 0.0])[2] ≈ [5.0]
    @test tsvd([202.0 0.0; 0.0 0.0], initvec=[1.0, 1.0])[2] ≈ [202.0]
    # Here it is the first one, because the start vector is in the null space of A'
    @test tsvd([202.0 0.0; 0.0 0.0], initvec=[0.0, 1.0])[2] ≈ [202.0]
    @test tsvd(fill(2.0, 1, 1))[2] ≈ [2.0]

    # It is zero or rounding noise for random start vectors
    for (A, k) in ((randn(1, 100), 1),
                   (randn(100, 1), 1),
                   ([202.0 0.0; 0.0 0.0], 1),
                   ([1.0 0.0; 0.0 1.0], 1),
                   ([1.0 0.0; 0.0 1.0], 2),
                   (complex.(randn(1, 10), randn(1, 10)), 1),
                   (randn(Float32, 10, 1), 1))
        for _ in 1:100
            test_against_svd(A, k)
        end
    end
end

@testset "Issues 28 and 49. All singular values of a $m by $n matrix" for
    (m, n) in ((4, 5), (5, 4), (10, 10), (60, 100), (100, 60))

    A = randn(m, n)
    test_against_svd(A, min(m, n))
    test_against_svd(complex.(A, randn(m, n)), min(m, n))
end

@testset "More singular values than the rank" begin
    A = randn(10, 2)*randn(2, 8)
    test_against_svd(A, 4)
    test_against_svd(A, 4, initvec=ones(10))
    test_against_svd(A', 4)
    test_against_svd(zeros(3, 2), 2)
    # A repeated singular value
    test_against_svd(Matrix(1.0I, 5, 5), 3)
end

@testset "Issue 47. More singular values than the matrix has" begin
    @test_throws ArgumentError tsvd(randn(4, 3), 4)
    @test_throws ArgumentError tsvd(randn(3, 4), 4)
end
