import numpy as np

class FlexibleSimVectorized:
    """
    Simulation with composable damage-feedback mechanisms.

    Each feedback mechanism is controlled by an independent boolean flag,
    allowing any combination to be active simultaneously:
      - varr:   damage-dependent division rate
      - vargam: damage-dependent asymmetry (gamma)
      - vareps: damage-dependent damage accumulation rate (epsilon)

    Division uses the stochastic progress-bar method from simulation.py.
    """

    def __init__(self, x0, xc, r, eps, gam, sig, sigr, dt, runnum, tmax, h0,
                 varr=False, vargam=False, vareps=False,
                 vargammethod="hill", varepsmethod="rep"):
        """
        Parameters
        ----------
        x0    : float – initial damage level
        xc    : float – critical damage threshold (death)
        r     : float – base division rate
        eps   : float – base damage drift
        gam   : float – base asymmetry fraction
        sig   : float – base damage noise intensity
        sigr  : float – division-progress noise intensity
        dt    : float – time step
        runnum: int   – number of independent cells to simulate
        tmax  : float – maximum simulation time
        h0    : float – extrinsic (background) hazard rate

        varr  : bool  – if True, division rate depends on damage
        vargam: bool  – if True, asymmetry depends on damage
        vareps: bool  – if True, damage drift depends on damage

        vargammethod : str – "hill" (default) or "lin"
            "hill" → sigmoidal Hill function:
                      gam_eff = gam + (1 - gam) / (1 + exp(-(x - 0.5) / c))
            "lin"  → linear clipping:
                      gam_eff = clip(gam + (x - x0) * c, 0, 1)

        varepsmethod : str – "rep" (default) or "lin"
            "rep"  → saturating repair (Hill-type):
                      eps_eff = eps - eps * x² / (c + x²)
            "lin"  → linear with noise adjustment:
                      eps_eff = max(eps + (x - x0) * c, 0)
                      sig_eff = sqrt(eps_eff)
        """
        self.x0 = x0
        self.xc = xc
        self.r = r
        self.eps = eps
        self.gam = gam
        self.sig = sig
        self.sigr = sigr
        self.dt = dt
        self.runnum = runnum
        self.tmax = tmax
        self.h0 = h0
        self.varr = varr
        self.vargam = vargam
        self.vareps = vareps
        self.vargammethod = vargammethod
        self.varepsmethod = varepsmethod

    # --------------------------------------------------------------------- #
    #  Main simulation
    # --------------------------------------------------------------------- #
    def simulatepois(self, coupling_factor, optionaldt=None, xo=None):
        """
        Run the simulation and return an array of death times.

        Parameters
        ----------
        coupling_factor : float
            Strength of the damage-feedback coupling.  Used by every
            active mechanism (varr / vargam / vareps).
        optionaldt : float or None
            Override the stored dt for this run.
        xo : float or None
            Override the stored x0 for this run.
        """
        dt = self.dt if optionaldt is None else optionaldt

        # --- Initialise state ---
        if xo is not None:
            x = np.full(self.runnum, xo)
        else:
            x = np.full(self.runnum, self.x0)

        div_progress = np.zeros(self.runnum)
        deathtimes   = np.full(self.runnum, np.nan)
        alive_mask   = np.ones(self.runnum, dtype=bool)
        default_sig  = np.full(self.runnum, self.sig)

        num_steps = int(self.tmax / dt)
        sqrt_dt   = np.sqrt(dt)

        for step in range(num_steps):
            if not np.any(alive_mask):
                break

            # ── A. Division rate ─────────────────────────────────────────
            if self.varr:
                current_r = self.r - coupling_factor * (x - self.x0)
                current_r = np.maximum(current_r, 0.001)
            else:
                current_r = np.full(self.runnum, self.r)

            # ── B. Update division progress (stochastic accumulator) ─────
            zt_div = np.random.normal(0, 1, self.runnum)
            division_increment = current_r * dt + self.sigr * sqrt_dt * zt_div
            div_progress[alive_mask] += division_increment[alive_mask]

            div_progress = np.maximum(div_progress, 0)
            div_condition = (div_progress >= 1.0) & alive_mask

            nt = div_condition.astype(int)
            if np.any(div_condition):
                div_progress[div_condition] = 0

            # ── C. Compute effective parameters ──────────────────────────
            curr_eps = np.full(self.runnum, self.eps)
            curr_gam = np.full(self.runnum, self.gam)
            curr_sig = default_sig.copy()

            # Epsilon / repair feedback
            if self.vareps:
                if self.varepsmethod == "lin":
                    curr_eps = np.maximum(
                        self.eps + (x - self.x0) * coupling_factor, 0
                    )
                    curr_sig = np.sqrt(curr_eps)
                else:  # "rep" (default) – saturating repair
                    curr_eps = self.eps - self.eps * (
                        x**2 / (coupling_factor + x**2)
                    )

            # Gamma / asymmetry feedback
            if self.vargam:
                if self.vargammethod == "lin":
                    curr_gam = np.clip(
                        self.gam + (x - self.x0) * coupling_factor, 0, 1
                    )
                else:  # "hill" (default) – sigmoidal Hill function
                    denom = 1 + np.exp(
                        np.clip(-(x - 0.5) / coupling_factor, -100, 100)
                    )
                    curr_gam = self.gam + (1 - self.gam) / denom

            # ── D. Update damage state X ─────────────────────────────────
            zt_damage = np.random.normal(0, 1, self.runnum)
            term1 = np.exp(
                dt * (curr_eps - 0.5 * curr_sig**2)
                + curr_sig * sqrt_dt * zt_damage
            )
            term2 = (1 + curr_gam) ** nt
            x[alive_mask] = x[alive_mask] * term1[alive_mask] * term2[alive_mask]

            # ── E. Check death ───────────────────────────────────────────
            damage_died  = (x >= self.xc) & alive_mask
            p_ext_death  = 1 - np.exp(-self.h0 * dt)
            external_died = (np.random.rand(self.runnum) < p_ext_death) & alive_mask

            just_died = damage_died | external_died
            if np.any(just_died):
                deathtimes[just_died] = (step + 1) * dt
                alive_mask[just_died] = False

        return deathtimes[~np.isnan(deathtimes)]

    # --------------------------------------------------------------------- #
    #  Convergence helpers
    # --------------------------------------------------------------------- #
    def _make_copy(self, **overrides):
        """Create a copy of this simulator with selected parameter overrides."""
        kw = dict(
            x0=self.x0, xc=self.xc, r=self.r, eps=self.eps,
            gam=self.gam, sig=self.sig, sigr=self.sigr, dt=self.dt,
            runnum=self.runnum, tmax=self.tmax, h0=self.h0,
            varr=self.varr, vargam=self.vargam, vareps=self.vareps,
            vargammethod=self.vargammethod, varepsmethod=self.varepsmethod,
        )
        kw.update(overrides)
        return FlexibleSimVectorized(**kw)

    def stabilitycheck(self):
        np.random.seed(123)
        runnumlist = np.logspace(2, 6, num=200)
        meanslist = []
        for n in runnumlist:
            sim = self._make_copy(runnum=int(n), h0=0)
            meanslist.append(np.mean(sim.simulatepois(1)))
        return [runnumlist, meanslist]

    def weakerrormeanpois(self):
        np.random.seed(123)
        finedt = 0.00001
        dtlist = np.logspace(np.log10(1e-4), np.log10(10), num=200)

        fine_sim = self._make_copy(dt=finedt, runnum=200000, h0=0)
        finemean = np.mean(fine_sim.simulatepois(1))

        meanresults = []
        for dt_val in dtlist:
            sim = self._make_copy(dt=dt_val, runnum=200000, h0=0)
            current_mean = np.mean(sim.simulatepois(1))
            meanresults.append([dt_val, current_mean])
            print(
                f"Difference of mean between the fine solver(dt={finedt}) "
                f"and coarser(dt={dt_val}): {finemean - current_mean}"
            )
        return finemean, meanresults