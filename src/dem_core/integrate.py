import warp as wp


@wp.kernel
def integrate_step1(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    omega: wp.array(dtype=wp.vec3),
    f: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=wp.float32),
    inertia: wp.array(dtype=wp.float32),
    gravity: wp.vec3,
    dt: float,
):
    """First two steps of velocity Verlet with rotational components:
    1. Calculate v(t + Δt/2) = v(t) + (1/2)a(t)Δt
       Calculate ω(t + Δt/2) = ω(t) + (1/2)α(t)Δt
    2. Calculate x(t + Δt) = x(t) + v(t + Δt/2)Δt
    """
    tid = wp.tid()

    # Step 1: First half-step velocity update using current acceleration
    a = f[tid] / mass[tid] + gravity
    v_half = v[tid] + a * (0.5 * dt)

    # Step 1b: First half-step angular velocity update
    alpha = torque[tid] / inertia[tid]
    omega_half = omega[tid] + alpha * (0.5 * dt)

    # Step 2: Position update using half-step velocity
    x[tid] = x[tid] + v_half * dt

    # Store half-step velocities for step 4
    v[tid] = v_half
    omega[tid] = omega_half


@wp.kernel
def integrate_step2(
    v: wp.array(dtype=wp.vec3),
    omega: wp.array(dtype=wp.vec3),
    f: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=wp.float32),
    inertia: wp.array(dtype=wp.float32),
    gravity: wp.vec3,
    dt: float,
):
    """Final step of velocity Verlet with rotational components:
    4. Calculate v(t + Δt) = v(t + Δt/2) + (1/2)a(t + Δt)Δt
       Calculate ω(t + Δt) = ω(t + Δt/2) + (1/2)α(t + Δt)Δt
    """
    tid = wp.tid()

    # Step 4: Second half-step velocity update using new acceleration
    a = f[tid] / mass[tid] + gravity
    v[tid] = v[tid] + a * (0.5 * dt)

    # Step 4b: Second half-step angular velocity update using new torque
    alpha = torque[tid] / inertia[tid]
    omega[tid] = omega[tid] + alpha * (0.5 * dt)