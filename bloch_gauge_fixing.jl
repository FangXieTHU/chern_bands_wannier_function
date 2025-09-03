

module BlochGaugeFixing
    include("elliptic_func.jl")
    include("plots.jl")

    using LinearAlgebra
    using Base.Threads

    function high_symmetry_line(kpts, hsps)
        n_hsps = size(hsps)[1]
        n_hsls = n_hsps - 1

        total_length = 0.0
        nodes = [0.0]
        for i in 1:n_hsls
            p1 = hsps[i, :]
            p2 = hsps[i+1, :]
            dp = p2 - p1
            total_length += norm(dp)
            push!(nodes, total_length)
        end

        kscas = LinRange(0, total_length, kpts+1)
        kvecs = zeros(Float64, kpts+1, 2)

        for k_idx in 1:kpts
            frag = 0
            k_sca = kscas[k_idx]
            k0 = zeros(Float64, 2)

            # determine which interval it belongs to
            for frag_idx in 1:n_hsps
                k0 = hsps[frag_idx, :]
                k0_sca = nodes[frag_idx]
                if k_sca < k0_sca
                    frag = frag_idx - 1
                    break
                end
            end

            k0 = hsps[frag, :]
            k0_sca = nodes[frag]
            Delta_k = hsps[frag + 1, :] - k0
            Delta_k /= norm(Delta_k)
            kvec = k0 + (k_sca - k0_sca) * Delta_k

            kvecs[k_idx, :] = kvec

        end

        kvecs[kpts+1, :] = hsps[n_hsps, :]

        kscas, kvecs, nodes

    end

    mutable struct TightBindingModel2D
        L1::Int64
        L2::Int64
        a1::Vector{Float64}
        a2::Vector{Float64}
        b1::Vector{Float64}
        b2::Vector{Float64}
        ef_modular::EllipticFunctions.ModularForm
        n_orb::Int64
        tau::Matrix{Float64}
        wf_array::Array{ComplexF64, 4}
        bands_array::Array{ComplexF64, 3}
    end

    function init_tb_model(L1, L2, a1, a2, b1, b2, tau)
        omega1 = b1[1] + im*b1[2]
        omega2 = b2[1] + im*b2[2]
        ef_modular = EllipticFunctions.init_modular(omega1, omega2)
        n_orb = size(tau)[1]

        wf_array = zeros(ComplexF64, 0, 0, 0, 0)
        bands_array = zeros(ComplexF64, 0, 0, 0)

        tb_model_core = TightBindingModel2D(L1, L2, a1, a2, b1, b2, ef_modular, n_orb, tau, wf_array, bands_array)
    end

    function embedding_matrix(tb_model::TightBindingModel2D, G1, G2)
        G = tb_model.b1 * G1 + tb_model.b2 * G2
        emb = zeros(ComplexF64, tb_model.n_orb, tb_model.n_orb)

        for i in 1:tb_model.n_orb
            emb[i, i] = exp(-im * dot(G, tb_model.tau[i, :]))
        end
        emb
    end

    function wilson_loop_x(tb_model)
        n_band = size(tb_model.wf_array)[4]
        
        emb_x = embedding_matrix(tb_model, 1, 0)
        w_array = zeros(ComplexF64, tb_model.L2, n_band, n_band)
        for k2 in 0:tb_model.L2-1
            w = Matrix{ComplexF64}(I, n_band, n_band)
            wf_init = tb_model.wf_array[mod1(0, tb_model.L1), mod1(k2, tb_model.L2), :, :]
            wf_final = emb_x * wf_init
            
            wf_prev = wf_init
            for k1 in 1:tb_model.L1-1
                wf = tb_model.wf_array[mod1(k1, tb_model.L1), mod1(k2, tb_model.L2), :, :]
                proj = adjoint(wf_prev) * wf
                F = svd(proj)
                w = w * (F.U * F.Vt)
                wf_prev = wf
            end
            proj = adjoint(wf_prev) * wf_final
            F = svd(proj)
            w = w * (F.U * F.Vt)
            w_array[mod1(k2, tb_model.L2), :, :] = w
        end
        w_array
    end

    function wilson_loop_y(tb_model)
        n_band = size(tb_model.wf_array)[4]

        emb_y = embedding_matrix(tb_model, 0, 1)
        w_array = zeros(ComplexF64, tb_model.L1, n_band, n_band)
        for k1 in 0:tb_model.L1-1
            w = Matrix{Float64}(I, n_band, n_band)
            wf_init = tb_model.wf_array[mod1(k1, tb_model.L1), mod1(0, tb_model.L2), :, :]
            wf_final = emb_y * wf_init

            wf_prev = wf_init
            for k2 in 1:tb_model.L2-1
                wf = tb_model.wf_array[mod1(k1, tb_model.L1), mod1(k2, tb_model.L2), :, :]
                proj = adjoint(wf_prev) * wf
                F = svd(proj)
                w = w * (F.U * F.Vt)
                wf_prev = wf
            end
            proj = adjoint(wf_prev) * wf_final
            F = svd(proj)
            w = w * (F.U * F.Vt)
            w_array[mod1(k1, tb_model.L1), :, :] = w
        end
        w_array
    end

    function qgt(tb_model)
        emb_x = embedding_matrix(tb_model, 1, 0)
        emb_y = embedding_matrix(tb_model, 0, 1)

        P_array = zeros(ComplexF64, tb_model.L1, tb_model.L2, tb_model.n_orb, tb_model.n_orb)
        dP_array = zeros(ComplexF64, tb_model.L1, tb_model.L2, 2, tb_model.n_orb, tb_model.n_orb)

        L1 = tb_model.L1
        L2 = tb_model.L2

        for k1 in 0:tb_model.L1-1
            for k2 in 0:tb_model.L2-1
                wf1 = tb_model.wf_array[mod1(k1, L1), mod1(k2, L2), :, :]

                if k1 != tb_model.L1-1
                    wf2 = tb_model.wf_array[mod1(k1+1, L1), mod1(k2, L2), :, :]
                else
                    wf2 = emb_x * tb_model.wf_array[mod1(k1+1, L1), mod1(k2, L2), :, :]
                end

                if k1 != tb_model.L1-1 && k2 != tb_model.L2-1
                    wf3 = tb_model.wf_array[mod1(k1+1,L1), mod1(k2+1,L2), :, :]
                elseif k1 == tb_model.L1-1 && k2 != tb_model.L2-1
                    wf3 = emb_x * tb_model.wf_array[mod1(k1+1,L1), mod1(k2+1,L2), :, :]
                elseif k1 != tb_model.L1-1 && k2 == tb_model.L2-1
                    wf3 = emb_y * tb_model.wf_array[mod1(k1+1,L1), mod1(k2+1,L2), :, :]
                elseif k1 == tb_model.L1-1 && k2 == tb_model.L2-1
                    wf3 = emb_x * emb_y * tb_model.wf_array[mod1(k1+1,L1), mod1(k2+1,L2), :, :]
                end

                if k2 != tb_model.L2-1
                    wf4 = tb_model.wf_array[mod1(k1,L1), mod1(k2+1,L2), :, :]
                else
                    wf4 = emb_y * tb_model.wf_array[mod1(k1,L1), mod1(k2+1,L2), :, :]
                end
                
                P1 = wf1 * adjoint(wf1)
                P2 = wf2 * adjoint(wf2)
                P3 = wf3 * adjoint(wf3)
                P4 = wf4 * adjoint(wf4)

                P_array[mod1(k1,L1), mod1(k2,L2), :, :] = (P1 + P2 + P3 + P4)/4
                for j in 1:2
                    if j == 1
                        dP_array[mod1(k1,L1), mod1(k2,L2), j, :, :] = (P3 - P4 + P2 - P1)/2
                    elseif j == 2
                        dP_array[mod1(k1,L1), mod1(k2,L2), j, :, :] = (P3 - P2 + P4 - P1)/2
                    end
                end
            end
        end

        Qgt_array = zeros(ComplexF64, tb_model.L1, tb_model.L2, 2, 2)
        for k1 in 1:tb_model.L1
            for k2 in 1:tb_model.L2
                for i in 1:2
                    for j in 1:2
                        Qgt_array[k1, k2, i, j] = tr(P_array[k1, k2, :, :] * dP_array[k1, k2, i, :, :] * dP_array[k1, k2, j, :, :] )
                    end
                end
            end
        end
        Qgt_array
    end

    function qgt_cartesian(tb_model)
        Qgt12 = qgt(tb_model)

        b1 = tb_model.b1
        b2 = tb_model.b2
        a1 = tb_model.a1
        a2 = tb_model.a2
        L1 = tb_model.L1
        L2 = tb_model.L2

        dk1 = 2*pi/L1
        dk2 = 2*pi/L2
        d2k = (b1[1]*b2[2]-b1[2]*b2[1])/(L1*L2)

        Qgt12[:, :, 1, 1] /= (dk1*dk1)
        Qgt12[:, :, 1, 2] /= (dk1*dk2)
        Qgt12[:, :, 2, 1] /= (dk2*dk1)
        Qgt12[:, :, 2, 2] /= (dk2*dk2)

        Qgt = zeros(ComplexF64, L1, L2, 2, 2)
        for left_xy in 1:2
            for right_xy in 1:2
                for left_12 in 1:2
                    if left_12 == 1
                        a_left = a1
                    elseif left_12 == 2
                        a_left = a2
                    end
                    for right_12 in 1:2
                        if right_12 == 1
                            a_right = a1
                        elseif right_12 == 2
                            a_right = a2
                        end
                        Qgt[:, :, left_xy, right_xy] += Qgt12[:, :, left_12, right_12] * a_left[left_xy] * a_right[right_xy]
                    end
                end
            end
        end
        Qgt
    end

    # following functions are only applicable for one-band wavefunctions
    function Berry_connection(tb_model)
        n_band = size(tb_model.wf_array)[4]
        if n_band != 1
            error("use single band wave functions!")
        end

        emb_x = embedding_matrix(tb_model, 1, 0)
        emb_y = embedding_matrix(tb_model, 0, 1)

        L1 = tb_model.L1
        L2 = tb_model.L2

        Adk_array = zeros(Float64, tb_model.L1, tb_model.L2, 2)

        for j in 1:2 # the directions a1 and a2
            for k1 in 0:tb_model.L1-1
                for k2 in 0:tb_model.L2-1
                    wf1 = tb_model.wf_array[mod1(k1, L1), mod1(k2, L2),:,1]
                    if j == 1

                        if k1 != tb_model.L1 - 1
                            wf2 = tb_model.wf_array[mod1(k1+1, L1), mod1(k2, L2), :,1]
                        else
                            wf2 = emb_x * tb_model.wf_array[mod1(k1+1, L1), mod1(k2, L2),:,1]
                        end

                    elseif j == 2

                        if k2 != tb_model.L2 - 1
                            wf2 = tb_model.wf_array[mod1(k1, L1), mod1(k2+1,L2), :,1]
                        else
                            wf2 = emb_y * tb_model.wf_array[mod1(k1, L1), mod1(k2+1, L2), :,1]
                        end

                    end
                    Adk_array[mod1(k1, L1), mod1(k2, L2), j] = angle(dot(wf1, wf2))
                end
            end
        end
        Adk_array
    end

    function Berry_connection_cartesian(tb_model)
        n_band = size(tb_model.wf_array)[4]
        if n_band != 1
            error("use single band wave functions!")
        end

        A = Berry_connection(tb_model)
        A_cartesian = zeros(Float64, tb_model.L1, tb_model.L2, 2)

        dk1 = 2*pi/tb_model.L1
        dk2 = 2*pi/tb_model.L2

        for k1 in 0:tb_model.L1-1
            for k2 in 0:tb_model.L2-1
                A1 = A[mod1(k1,tb_model.L1), mod1(k2, tb_model.L2), 1]/dk1
                A2 = A[mod1(k1,tb_model.L1), mod1(k2, tb_model.L2), 2]/dk2

                A_cartesian[mod1(k1,tb_model.L1), mod1(k2, tb_model.L2), :] = A1 * tb_model.a1 + A2 * tb_model.a2

            end
        end
        A_cartesian
    end

    function Berry_connection_divergence(tb_model)
        n_band = size(tb_model.wf_array)[4]
        if n_band != 1
            error("use single band wave functions!")
        end

        L1 = tb_model.L1
        L2 = tb_model.L2

        b1 = tb_model.b1
        b2 = tb_model.b2

        dk1 = 2*pi/L1
        dk2 = 2*pi/L2

        V_bz = abs(tb_model.b1[1]*tb_model.b2[2] - tb_model.b1[2]*tb_model.b2[1])
        coef = 4*pi*pi/(V_bz*V_bz)

        Adk_array = Berry_connection(tb_model)

        dA_array = zeros(Float64, L1, L2)

        for k1 in 0:L1-1
            for k2 in 0:L2-1
                d1A1 = (Adk_array[mod1(k1, L1), mod1(k2, L2), 1] - Adk_array[mod1(k1-1,L1), mod1(k2,L2), 1])/(dk1*dk1)
                d2A2 = (Adk_array[mod1(k1, L1), mod1(k2, L2), 2] - Adk_array[mod1(k1,L1), mod1(k2-1,L2), 2])/(dk2*dk2)
                d1A2 = (1/4) * (Adk_array[mod1(k1+1,L1), mod1(k2,L2), 2] - Adk_array[mod1(k1-1,L1), mod1(k2,L2), 2] + Adk_array[mod1(k1+1,L1), mod1(k2-1,L2), 2] - Adk_array[mod1(k1-1,L1), mod1(k2-1,L2), 2])/(dk1*dk2)
                d2A1 = (1/4) * (Adk_array[mod1(k1,L1), mod1(k2+1,L2), 1] - Adk_array[mod1(k1,L1), mod1(k2-1,L2), 1] + Adk_array[mod1(k1-1,L1), mod1(k2+1,L2), 1] - Adk_array[mod1(k1-1,L1), mod1(k2-1,L2), 1])/(dk1*dk2)

                dA_array[mod1(k1,L1), mod1(k2,L2)] = dot(b1, b1) * d2A2 + dot(b2, b2) * d1A1 - dot(b1, b2) * (d1A2 + d2A1)
            end
        end
        dA_array *= coef
        dA_array
    end

    function Berry_curvature(tb_model)

        n_band = size(tb_model.wf_array)[4]
        if n_band != 1
            error("use single band wave functions!")
        end

        emb_x = embedding_matrix(tb_model, 1, 0)
        emb_y = embedding_matrix(tb_model, 0, 1)

        L1 = tb_model.L1
        L2 = tb_model.L2

        Bd2k_array = zeros(Float64, tb_model.L1, tb_model.L2)

        for k1 in 0:tb_model.L1-1
            for k2 in 0:tb_model.L2-1
                wf1 = tb_model.wf_array[mod1(k1, L1), mod1(k2,L2), :, 1]

                if k1 != tb_model.L1 - 1
                    wf2 = tb_model.wf_array[mod1(k1+1, L1), mod1(k2,L2),:,1]
                else
                    wf2 = emb_x * tb_model.wf_array[mod1(k1+1, L1), mod1(k2,L2),:,1]
                end

                if k1 != tb_model.L1-1 && k2 != tb_model.L2-1
                    wf3 = tb_model.wf_array[mod1(k1+1, L1), mod1(k2+1, L2),:,1]
                elseif k1 == tb_model.L1-1 && k2 != tb_model.L2-1
                    wf3 = emb_x * tb_model.wf_array[mod1(k1+1, L1), mod1(k2+1, L2),:,1]
                elseif k1 != tb_model.L1-1 && k2 == tb_model.L2-1
                    wf3 = emb_y * tb_model.wf_array[mod1(k1+1, L1), mod1(k2+1, L2),:,1]
                else
                    wf3 = emb_x * emb_y * tb_model.wf_array[mod1(k1+1, L1), mod1(k2+1, L2),:,1]
                end

                if k2 != tb_model.L2 - 1
                    wf4 = tb_model.wf_array[mod1(k1, L1), mod1(k2+1,L2),:,1]
                else
                    wf4 = emb_y * tb_model.wf_array[mod1(k1, L1), mod1(k2+1,L2),:,1]
                end

                w = (adjoint(wf1) * wf2) * (adjoint(wf2) * wf3) * (adjoint(wf3) * wf4) * (adjoint(wf4) * wf1)

                Bd2k_array[mod1(k1, L1), mod1(k2,L2)] = angle(w)

            end
        end
        Bd2k_array
    end

    function wannier_function(tb_model::TightBindingModel2D)
        L1 = tb_model.L1
        L2 = tb_model.L2

        n_band = size(tb_model.wf_array)[4]

        if n_band != 1
            error("use single band wave functions!")
        end

        # prepare all the necessary exponential factors
        exp1 = zeros(ComplexF64, L1)
        exp2 = zeros(ComplexF64, L2)
        exp1_tau_alpha = zeros(ComplexF64, L1, tb_model.n_orb)
        exp2_tau_alpha = zeros(ComplexF64, L2, tb_model.n_orb)

        for ii in 0:L1-1
            exp1[mod1(ii, L1)] = exp(im*ii*2*pi/L1)
        end
        for jj in 0:L2-1
            exp2[mod1(jj, L2)] = exp(im*jj*2*pi/L2)
        end

        for k1 in 0:L1-1
            for alpha in 1:tb_model.n_orb
                k = (k1/L1) * tb_model.b1
                exp1_tau_alpha[mod1(k1,L1), alpha] = exp(im * dot(k, tb_model.tau[alpha, :]))
            end
        end

        for k2 in 0:L2-1
            for alpha in 1:tb_model.n_orb
                k = (k2/L2) * tb_model.b2
                exp2_tau_alpha[mod1(k2,L2), alpha] = exp(im * dot(k, tb_model.tau[alpha, :]))
            end
        end

        wannier_function = zeros(ComplexF64, tb_model.L1, tb_model.L2, tb_model.n_orb)
        @Base.Threads.threads for x1 in 0:L1-1
            for x2 in 0:L2-1
                for alpha in 1:tb_model.n_orb
                    for k1 in 0:L1-1
                        for k2 in 0:L2-1

                            phase = exp1[mod1(k1*x1,L1)] * exp2[mod1(k2*x2, L2)] * exp1_tau_alpha[mod1(k1, L1), alpha] * exp2_tau_alpha[mod1(k2,L2), alpha]

                            wannier_function[mod1(x1, L1), mod1(x2, L2), alpha] += (1/(L1*L2)) * tb_model.wf_array[mod1(k1, L1), mod1(k2, L2), alpha, 1] * phase
                        end
                    end
                end
            end
        end
        wannier_function
    end

    # this function finds the nearest phase angle (up to 2 pi n) to another phase angle
    function find_nearest_phase_angle(angle_prev, angle)
        diff_min = Inf
        angle_best = angle
        for m in -4:4
            angle_next = angle + 2*pi*m 
            difference = abs(angle_next - angle_prev)
            if difference < diff_min
                diff_min = difference
                angle_best = angle_next
            end
        end
        angle_best
    end

    function Poisson_equation(tb_model, f_array)
        # solve the poisson equation ∇^2 ϕ = f

        # Fourier transformation factors
        L1 = tb_model.L1
        L2 = tb_model.L2
        exp_1 = zeros(ComplexF64, tb_model.L1)
        exp_2 = zeros(ComplexF64, tb_model.L2)

        for x1 in 0:tb_model.L1-1
            exp_1[mod1(x1,L1)] = exp(im*2*pi*x1/tb_model.L1)
        end
        for x2 in 0:tb_model.L2-1
            exp_2[mod1(x2,L2)] = exp(im*2*pi*x2/tb_model.L2)
        end

        Fr_array = zeros(ComplexF64, tb_model.L1, tb_model.L2)
        @threads for x1 in 0:tb_model.L1-1
            for x2 in 0:tb_model.L2-1
                for k1 in 0:tb_model.L1-1
                    for k2 in 0:tb_model.L2-1
                        Fr_array[mod1(x1,L1), mod1(x2,L2)] += f_array[mod1(k1,L1), mod1(k2,L2)] * exp_1[mod1(k1*x1, tb_model.L1)] * exp_2[mod1(k2*x2, tb_model.L2)]
                    end
                end
            end
        end

        half_L1 = fld(tb_model.L1, 2)
        half_L2 = fld(tb_model.L2, 2)

        poisson_solution = zeros(ComplexF64, tb_model.L1, tb_model.L2)
        @threads for k1 in 0:tb_model.L1-1
            for k2 in 0:tb_model.L2-1
                for x1 in -half_L1:half_L1-1
                    for x2 in -half_L2:half_L2-1
                        if (x1, x2) != (0, 0)
                            R = x1 * tb_model.a1 + x2 * tb_model.a2
                            R_square = dot(R, R)

                            Fr = Fr_array[mod1(x1, tb_model.L1), mod1(x2, tb_model.L2)]

                            poisson_solution[mod1(k1,L1), mod1(k2,L2)] += real(Fr * conj(exp_1[mod1(x1*k1, tb_model.L1)] * exp_2[mod1(x2*k2, tb_model.L2)])) / R_square
                        end
                    end
                end
            end
        end
        poisson_solution /= (tb_model.L1 * tb_model.L2)
        poisson_solution
    end

    function smooth_gauge_transformation!(tb_model)
        n_band = size(tb_model.wf_array)[4]
        if n_band != 1
            error("use single band wave functions!")
        end

        wx_array = wilson_loop_x(tb_model)[:, 1, 1]
        wy_array = wilson_loop_y(tb_model)[:, 1, 1]

        for k2 in 0:tb_model.L2-1
            if k2 == 0
                w = wx_array[mod1(k2, tb_model.L2)]
                step_phase = angle(w)/tb_model.L1

                for k1 in 1:tb_model.L1-1
                    wf_last = tb_model.wf_array[mod1(k1-1, tb_model.L1), mod1(k2, tb_model.L2), :,1]
                    wf = tb_model.wf_array[mod1(k1, tb_model.L1), mod1(k2, tb_model.L2), :,1]
                    phase = angle(dot(wf_last, wf))
                    tb_model.wf_array[mod1(k1, tb_model.L1), mod1(k2, tb_model.L2), :,1] *= exp(im*(step_phase - phase))
                end

            elseif k2 != 0

                for k1 in 0:tb_model.L1-1
                    wf_last = tb_model.wf_array[mod1(k1, tb_model.L1), mod1(k2-1, tb_model.L2), :,1]
                    wf = tb_model.wf_array[mod1(k1, tb_model.L1), mod1(k2, tb_model.L2), :,1]
                    phase = angle(dot(wf_last, wf))
                    tb_model.wf_array[mod1(k1, tb_model.L1), mod1(k2, tb_model.L2), :,1] *= exp(-im*phase)
                end
            end
        end

        phase_prev = angle(wy_array[mod1(0, tb_model.L1)])
        for k1 in 0:tb_model.L1-1
            w = wy_array[mod1(k1, tb_model.L1)]
            if k1 == 0
                phase = angle(w)
            else
                phase = find_nearest_phase_angle(phase_prev, angle(w))
            end

            for k2 in 0:tb_model.L2-1
                tb_model.wf_array[mod1(k1, tb_model.L1), mod1(k2, tb_model.L2), :,1] *= exp(im * phase * k2/tb_model.L2)
            end
            phase_prev = phase
        end
    end

    function vortex_gauge_transformation!(tb_model, kv1, kv2, vorticity)
        n_band = size(tb_model.wf_array)[4]
        if n_band != 1
            error("use single band wave functions!")
        end

        omega1 = tb_model.ef_modular.omega1
        omega2 = tb_model.ef_modular.omega2
        eta1 = tb_model.ef_modular.eta1
        eta2 = tb_model.ef_modular.eta2

        kv = kv1 * tb_model.b1 + kv2 * tb_model.b2
        z0 = kv[1] + im*kv[2]

        B = im * pi * (conj(omega1) * omega2 + omega1 * conj(omega2))/((conj(omega1) * omega2 - omega1 * conj(omega2))^2)
        A = - (2 * B * conj(omega2) + eta2)/(2 * omega2)
        E1 = imag((eta1 * omega1/2 - eta1 * z0) + A * omega1 * omega1 + B * conj(omega1) * omega1)
        E2 = imag((eta2 * omega2/2 - eta2 * z0) + A * omega2 * omega2 + B * conj(omega2) * omega2)
        C = (2*im * (conj(omega2) * (pi - E1) - conj(omega1) * (pi - E2)))/(omega1 * conj(omega2) - conj(omega1) * omega2)

        chi_array = zeros(ComplexF64, tb_model.L1, tb_model.L2)
        for k1 in 0:tb_model.L1-1
            for k2 in 0:tb_model.L2-1
                k = ((k1)/tb_model.L1) * tb_model.b1 + ((k2)/tb_model.L2) * tb_model.b2
                z = k[1] + im*k[2]

                sigma = EllipticFunctions.weierstrass_sigma_function(tb_model.ef_modular, z - z0)
                chi = 0.0
                if sigma != 0.0
                    chi = -vorticity * log(sigma)
                else
                    chi = 0.0
                end
                chi += -vorticity * (A*(z^2) + B*conj(z)*z + C*z)
                phase = exp(im*imag(chi))
                tb_model.wf_array[mod1(k1, tb_model.L1), mod1(k2, tb_model.L2), :,1] *= phase
                chi_array[mod1(k1, tb_model.L1), mod1(k2, tb_model.L2)] = phase
            end
        end
        chi_array
    end

    function coulomb_gauge_transformation!(tb_model)

        n_band = size(tb_model.wf_array)[4]
        if n_band != 1
            error("use single band wave functions!")
        end

        wx_array = wilson_loop_x(tb_model)[:, 1, 1]
        wy_array = wilson_loop_y(tb_model)[:, 1, 1]
        Bd2k_array = Berry_curvature(tb_model)
        Chern_number = sum(Bd2k_array)/(2*pi)

        dk1 = 2*pi/tb_model.L1
        dk2 = 2*pi/tb_model.L2

        b1 = tb_model.b1
        b2 = tb_model.b2
        L1 = tb_model.L1
        L2 = tb_model.L2

        dA_array = zeros(Float64, L1, L2)

        for k1 in 1:tb_model.L1
            theta_x = angle(wy_array[k1])
            theta_x_forward = find_nearest_phase_angle(theta_x, angle(wy_array[mod1(k1+1, tb_model.L1)]))
            theta_x_backward = find_nearest_phase_angle(theta_x, angle(wy_array[mod1(k1-1, tb_model.L1)]))
            for k2 in 1:tb_model.L2
                for k2p in 0:k2-1
                    dA_array[k1, k2] += dot(b2, b2) * (Bd2k_array[mod1(k1-1, L1), mod1(k2p,L2)] - Bd2k_array[k1, mod1(k2p,L2)])/(dk1*dk1)
                end
                dA_array[k1, k2] += dot(b2, b2) * (k2/L2) * (theta_x_forward + theta_x_backward - 2*theta_x)/(dk1*dk1)
                dA_array[k1, k2] += -dot(b1, b2) * (1/pi) * (theta_x_forward - theta_x_backward)/(2*dk1)
                dA_array[k1, k2] += dot(b1, b2) * (Bd2k_array[k1, k2] + Bd2k_array[mod1(k1-1,L1), k2] + Bd2k_array[k1, mod1(k2-1, L2)] + Bd2k_array[mod1(k1-1, L1), mod1(k2-1,L2)])/(4*dk1*dk2)
                dA_array[k1, k2] += dot(b1, b2) * Chern_number/2*pi
            end
        end
        V_bz = abs(b1[1]*b2[2] - b1[2]*b2[1])
        coef = 4*pi*pi/(V_bz*V_bz)
        dA_array *= coef
        
        chi_coulomb = Poisson_equation(tb_model, dA_array)

        for k1 in 1:tb_model.L1
            for k2 in 1:tb_model.L2
                tb_model.wf_array[k1, k2, :,1] *= exp(im*chi_coulomb[k1, k2])
            end
        end

        return dA_array
    end

    function translation_gauge_transformation!(tb_model, d1, d2)
        n_band = size(tb_model.wf_array)[4]
        if n_band != 1
            error("use single band wave functions!")
        end

        d = d1 * tb_model.a1 + d2 * tb_model.a2

        for k1 in 1:tb_model.L1
            for k2 in 1:tb_model.L2
                k = (k1/tb_model.L1) * tb_model.b1 + (k2/tb_model.L2) * tb_model.b2
                chi = dot(k, d)
                tb_model.wf_array[k1, k2, :,1] *= exp(im*chi)
            end
        end
    end

    function smooth_vortex_potential(tb_model)
        n_band = size(tb_model.wf_array)[4]
        if n_band != 1
            error("use single band wave functions!")
        end

        Bd2k = Berry_curvature(tb_model)
        dk1 = tb_model.b1/tb_model.L1
        dk2 = tb_model.b2/tb_model.L2
        d2k = dk1[1]*dk2[2] - dk1[2]*dk2[1]
        B = Bd2k/d2k
        phi = Poisson_equation(tb_model, B)
    end

    function lattice_truncation(tb_model, trunc_L1, trunc_L2)
        n_band = size(tb_model.wf_array)[4]
        if n_band != 1
            error("use single band wave functions!")
        end

        test1 = mod(tb_model.L1, trunc_L1)
        test2 = mod(tb_model.L2, trunc_L2)
        if test1 != 0 || test2 != 0
            error("change the system length!")
        end

        factor1 = fld(tb_model.L1, trunc_L1)
        factor2 = fld(tb_model.L2, trunc_L2)

        trunc_wf_array = zeros(ComplexF64, trunc_L1, trunc_L2, tb_model.n_orb, n_band)
        trunc_bands_array = zeros(ComplexF64, trunc_L1, trunc_L2, tb_model.n_orb)

        for trunc_k1 in 0:trunc_L1-1
            for trunc_k2 in 0:trunc_L2-1
                k1 = trunc_k1 * factor1
                k2 = trunc_k2 * factor2

                trunc_wf_array[mod1(trunc_k1, trunc_L1), mod1(trunc_k2, trunc_L2),:,:] = tb_model.wf_array[mod1(k1, tb_model.L1), mod1(k2, tb_model.L2),:,:]
                trunc_bands_array[mod1(trunc_k1, trunc_L1), mod1(trunc_k2, trunc_L2),:] = tb_model.bands_array[mod1(k1, tb_model.L1), mod1(k2, tb_model.L2), :]
            end
        end

        tb_model.L1 = trunc_L1
        tb_model.L2 = trunc_L2
        tb_model.wf_array = trunc_wf_array
        tb_model.bands_array = trunc_bands_array

    end

end