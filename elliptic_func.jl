# this file computes the most common elliptic functions

module EllipticFunctions

    varpi = 2.62205755429212

    struct ModularForm
        omega1::ComplexF64
        omega2::ComplexF64
        eta1::ComplexF64
        eta2::ComplexF64
        tau::ComplexF64
        theta1_prime::ComplexF64
        theta1_triple_prime::ComplexF64
    end

    function init_modular(omega1, omega2; n_cutoff=100)
        test = real(omega1)*imag(omega2) - real(omega2)*imag(omega1)

        if test < 0
            error("swap omega1 and omega2!\n")
        end

        tau = omega2/omega1

        theta1_prime = 0.0*im
        theta1_triple_prime = 0.0*im

        for ii in -n_cutoff:n_cutoff
            theta1_prime += -exp(im * pi * tau * (ii+0.5)*(ii+0.5) + im * 0.0 * (2 * ii + 1)) * (-1)^ii * im * (im * (2*ii+1))
            theta1_triple_prime += -exp(im * pi * tau * (ii+0.5)*(ii+0.5) + im * 0.0 * (2 * ii + 1)) * (-1)^ii * im * (im * (2*ii+1))^3
        end

        eta1 = -pi^2/(3*omega1) * (theta1_triple_prime/theta1_prime)
        eta2 = (omega2*eta1 - 2*pi*im)/omega1

        modular = ModularForm(omega1, omega2, eta1, eta2, tau, theta1_prime, theta1_triple_prime)

    end

    function Jacobi_theta(modular, n, z; n_cutoff=100)
        J = 0.0 * im
        if n == 1
            for ii in -n_cutoff:n_cutoff
                J += -exp(im * pi * modular.tau * (ii+0.5)^2 + im * z * (2*ii+1)) * (-1)^ii * im
            end
            return J
        elseif n == 2
            for ii in -n_cutoff:n_cutoff
                J += exp(im * pi * modular.tau * (ii+0.5)^2 + im * z * (2 * ii + 1))
            end
            return J
        elseif n == 3
            for ii in -n_cutoff:n_cutoff
                J += exp(im * pi * modular.tau * ii^2 + im * 2 * ii * z)
            end
            return J
        elseif n == 4
            for ii in -n_cutoff:n_cutoff
                J += (-1)^ii * exp(im * pi * modular.tau * ii^2 + im * 2 * ii * z)
            end 
            return J
        else
            return 0.0
        end
    end

    function generalized_Jacobi_function(modular, z, a, b; n_cutoff=100)
        J = 0.0 * im
        for ii in -n_cutoff:n_cutoff
            J += exp(im * pi * modular.tau * (ii+a)^2 + 2*im*(ii+a)*(z+pi*b))
        end
        return J
    end

    function generalized_Jacobi_prime(modular, z, a, b; n_cutoff=100)
        Jp = 0.0 * im
        for ii in -n_cutoff:n_cutoff
            Jp += (2*im*(ii+a)) * exp(im*pi*modular.tau*(ii+a)^2 + 2*im*(ii+a)*(z+pi*b))
        end
        return Jp
    end

    function weierstrass_sigma_function(modular, z; n_cutoff=100)
        v = pi*z/(modular.omega1)
        sigma = (modular.omega1/(pi*modular.theta1_prime)) * exp(-v^2*modular.theta1_triple_prime/(6*modular.theta1_prime)) * Jacobi_theta(modular, 1, v; n_cutoff=n_cutoff)
        return sigma
    end

    function modified_sigma_function(modular, z; n_cutoff)
        sigma = weierstrass_sigma_function(modular, z, n_cutoff=n_cutoff)
        V = real(modular.omega1)*imag(modular.omega2) - real(modular.omega2)*imag(modular.omega1)
        G = pi*conj(modular.omega1)/(V*modular.omega1) - modular.eta1/modular.omega1
        sigma_mod = sigma * exp(z*z*G/2)
        return sigma_mod
    end

end