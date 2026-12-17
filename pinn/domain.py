"""Spatial and space-time domain sampling for PINN collocation points."""

import torch


class Space2d:
    """2D spatial domain [a, b] x [c, d]."""

    def __init__(self, a, b, c, d):
        self.a = a
        self.b = b
        self.c = c
        self.d = d

    def uniform_points(self, n, boundary=True):
        """Return (n*n, 2) grid points.  boundary=True includes the edges."""
        if boundary:
            x1 = torch.linspace(self.a, self.b, steps=n).view(-1, 1)
            x2 = torch.linspace(self.c, self.d, steps=n).view(-1, 1)
        else:
            x1 = torch.linspace(self.a, self.b, steps=n)[1:-1].view(-1, 1)
            x2 = torch.linspace(self.c, self.d, steps=n)[1:-1].view(-1, 1)
        if x1.numel() == 0 or x2.numel() == 0:
            return x1.new_empty((0, 2))

        xp = []
        for x2i in x2:
            xp.append(torch.hstack((x1, x2i.expand_as(x1))))
        return torch.vstack(xp)

    def random_points(self, nx):
        """Return (nx, 2) uniformly random points."""
        xr = torch.rand(nx, 2)
        x1 = (self.b - self.a) * xr[:, 0] + self.a
        x2 = (self.d - self.c) * xr[:, 1] + self.c
        return torch.vstack((x1, x2)).t()

    def uniform_boundary_points(self, n):
        """Return 4*n points on the four edges of the rectangle."""
        x1 = torch.linspace(self.a, self.b, steps=n).view(-1, 1)
        x2 = torch.linspace(self.c, self.d, steps=n).view(-1, 1)

        xp = [
            torch.hstack((x1, torch.full((len(x1), 1), self.c))),   # bottom
            torch.hstack((x1, torch.full((len(x1), 1), self.d))),   # top
            torch.hstack((torch.full((len(x2), 1), self.a), x2)),   # left
            torch.hstack((torch.full((len(x2), 1), self.b), x2)),   # right
        ]
        return torch.vstack(xp)


class Space2dxTime:
    """Space-time domain [a,b]x[c,d] x [t0, t1]."""

    def __init__(self, spacedomain, t0, t1):
        self.spacedomain = spacedomain
        self.t0 = t0
        self.t1 = t1

    def uniform_points(self, nx, nt, boundary=True, ini=True):
        """Return (nx*nx*nt, 3) space-time grid points."""
        xp = self.spacedomain.uniform_points(nx, boundary)
        if ini:
            tp = torch.linspace(self.t0, self.t1, steps=nt).view(-1, 1)
        else:
            tp = torch.linspace(
                self.t0 + (self.t1 - self.t0) / (nt - 1),
                self.t1, steps=nt - 1,
            ).view(-1, 1)

        xtp = []
        for ti in tp:
            xtp.append(torch.hstack((xp, ti.expand(xp.size(0), 1))))
        return torch.vstack(xtp)

    def random_points(self, nx, nt):
        """Return (nx*nt, 3) random space-time points."""
        tr = torch.rand(nt, 1)
        tp = (self.t1 - self.t0) * tr + self.t0
        xtp = []
        for ti in tp:
            xp = self.spacedomain.random_points(nx)
            xtp.append(torch.hstack((xp, ti.expand(xp.size(0), 1))))
        return torch.vstack(xtp)

    def ini_points(self, nx):
        """Return (nx*nx, 3) points at t = t0 (initial time)."""
        xp = self.spacedomain.uniform_points(nx)
        return torch.hstack((xp, torch.full((xp.size(0), 1), self.t0)))

    def final_points(self, nx):
        """Return (nx*nx, 3) points at t = t1 (terminal time)."""
        xp = self.spacedomain.uniform_points(nx)
        return torch.hstack((xp, torch.full((xp.size(0), 1), self.t1)))

    def uniform_boundary_points(self, nx, nt):
        """Boundary x interior-time points for parabolic BC enforcement."""
        xp = self.spacedomain.uniform_boundary_points(nx)
        dt = (self.t1 - self.t0) / (nt - 1)
        tp = torch.linspace(self.t0 + dt, self.t1, steps=nt - 1).view(-1, 1)
        xtp = []
        for ti in tp:
            xtp.append(torch.hstack((xp, ti.expand(xp.size(0), 1))))
        return torch.vstack(xtp)
