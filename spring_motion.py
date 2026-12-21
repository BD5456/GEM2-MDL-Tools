"""Damped spring integration for editable, offline vehicle inertia baking."""
import math


def response(forces, *, fps, frequency=2., damping=.35, mass=1., end_fade=.2):
    forces = list(forces)
    if not forces:
        return []
    omega = math.tau * max(.01, float(frequency))
    ratio, mass = max(0., float(damping)), max(.001, float(mass))
    dt = 1. / max(1., float(fps))
    steps = max(4, math.ceil(dt * omega * max(1., ratio) * 8))
    h, x, velocity = dt / steps, 0., 0.
    result = [0.]

    def acceleration(position, speed, force):
        return force / mass - 2. * ratio * omega * speed - omega * omega * position

    for index in range(1, len(forces)):
        for step in range(steps):
            start = forces[index - 1] + (forces[index] - forces[index - 1]) * step / steps
            end = forces[index - 1] + (forces[index] - forces[index - 1]) * (step + 1) / steps
            middle = (start + end) * .5
            # RK4 handles both lightly damped oscillation and stiff responses.
            k1x, k1v = velocity, acceleration(x, velocity, start)
            k2x = velocity + h * k1v / 2
            k2v = acceleration(x + h * k1x / 2, k2x, middle)
            k3x = velocity + h * k2v / 2
            k3v = acceleration(x + h * k2x / 2, k3x, middle)
            k4x = velocity + h * k3v
            k4v = acceleration(x + h * k3x, k4x, end)
            x += h * (k1x + 2 * k2x + 2 * k3x + k4x) / 6
            velocity += h * (k1v + 2 * k2v + 2 * k3v + k4v) / 6
        result.append(x)
    fade = max(0., min(1., end_fade))
    if fade:
        for index in range(len(result)):
            u = min(1., max(0., (index / max(1, len(result) - 1) - (1. - fade)) / fade))
            result[index] *= 1. - u * u * u * (10. - 15. * u + 6. * u * u)
    return result


def acceleration(samples, fps):
    return [0.] + [(samples[i + 1] - 2 * samples[i] + samples[i - 1]) * fps * fps
                   for i in range(1, len(samples) - 1)] + [0.]
