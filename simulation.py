import numpy as np
from scipy.special import erfc

RUN_NUM = 5000      
TMAX = 30           
DT = 0.1            
X0 = 0.1            
XC = 1.0            
SIGR = 0.1          
EPS = 1e-10  

class FlexibleSimVectorized:
    def __init__(self, method, x0, xc, r, eps, gam, sig, sigr, dt, runnum, tmax, h0, smethod=None,trunc=1):
        self.method = method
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
        self.smethod = smethod
        self.trunc = trunc

    def simulatepois(self, coupling_factor, optionaldt=None, xo=None):
        dt = self.dt if optionaldt is None else optionaldt
        
        if xo is not None:
            x = np.full(self.runnum, xo)
        else:
            x = np.full(self.runnum, self.x0)

        # Division tracking
        div_progress = np.zeros(self.runnum)
        deathtimes = np.full(self.runnum, np.nan)
        alive_mask = np.ones(self.runnum, dtype=bool)
        default_sig = np.full(self.runnum, self.sig)
        
        num_steps = int(self.tmax / dt)
        sqrt_dt = np.sqrt(dt)

        for step in range(num_steps):
            if not np.any(alive_mask):
                break
            
            if self.smethod == "varr":
                current_r = self.r - coupling_factor * (x - self.x0)
                current_r = np.maximum(current_r, 0.001)
            else:
                # Constant rate r0
                current_r = np.full(self.runnum, self.r)

            # Update Division Progress
            zt_div = np.random.normal(0, 1, self.runnum)
            division_increment = (current_r * dt) + (self.sigr * sqrt_dt * zt_div)
            div_progress[alive_mask] += division_increment[alive_mask]
            
            div_progress = np.maximum(div_progress, 0)
            div_condition = (div_progress >= 1.0) & alive_mask
            
            # Division event
            nt = div_condition.astype(int)
            if np.any(div_condition):
                div_progress[div_condition] = 0

            #Calculate Parameters
            curr_eps = np.full(self.runnum, self.eps)
            curr_gam = np.full(self.runnum, self.gam)
            curr_sig = default_sig.copy()

            if self.smethod == "vareps":
                curr_eps = np.maximum(self.eps + (x - self.x0) * coupling_factor, 0)
                curr_sig = np.sqrt(curr_eps)
            elif self.smethod == "vargam":
                curr_gam = np.clip(self.gam + (x - self.x0) * coupling_factor, 0, 1)
            elif self.smethod == "hillgam":
                denom = 1 + np.exp(np.clip(-(x - 0.5) / coupling_factor, -100, 100))
                curr_gam = self.gam + (1 - self.gam) / denom
            elif self.smethod == "varnoise":
                curr_sig = (self.sig * coupling_factor) * np.sqrt(np.maximum(abs(x-self.x0), 1e-8))
            elif self.smethod == "repair":
                curr_eps = self.eps - self.eps * (x**2 / (coupling_factor + x**2))

            # Update X 
            zt_damage = np.random.normal(0, 1, self.runnum)
            term1 = np.exp(dt * (curr_eps - 0.5 * curr_sig**2) + curr_sig * sqrt_dt * zt_damage)
            term2 = (1 + curr_gam)**nt
            x[alive_mask] = x[alive_mask] * term1[alive_mask] * term2[alive_mask]

            #Check Death 
            damage_died = (x >= self.xc) & alive_mask
            p_ext_death = 1 - np.exp(-self.h0 * dt)
            external_died = (np.random.rand(self.runnum) < p_ext_death) & alive_mask

            just_died = damage_died | external_died
            if np.any(just_died):
                deathtimes[just_died] = (step + 1) * dt
                alive_mask[just_died] = False

        return deathtimes[~np.isnan(deathtimes)]
    
    def stabilitycheck(self):
        np.random.seed(123)
        runnumlist = np.logspace(2,6,num=200)
        meanslist = []
        for i in runnumlist:
            meanslist.append(np.mean(FlexibleSimVectorized(self.method,self.x0,self.xc,self.r,self.eps,self.gam,self.sig,self.sigr,self.dt,int(i),self.tmax,0,self.smethod).simulatepois(1)))
        return[runnumlist,meanslist]

    def weakerrormeanpois(self):
        np.random.seed(123)
        finedt = 0.00001
        dtlist = np.logspace(np.log10(10**-4), np.log10(10), num=200)        
        finesolver = FlexibleSimVectorized(self.method, self.x0, self.xc, self.r, self.eps, self.gam, self.sig, self.sigr, finedt, 200000, self.tmax, 0,self.smethod)
        finesolved = finesolver.simulatepois(1)
        finemean = np.mean(finesolved)
        
        meanresults = []
        for dt in dtlist:
            a = FlexibleSimVectorized(self.method, self.x0, self.xc, self.r, self.eps, self.gam, self.sig, self.sigr, dt, 200000, self.tmax, 0,self.smethod)
            sim_data = a.simulatepois(1)
            current_mean = np.mean(sim_data)
            meanresults.append([dt, current_mean])
            print(f"Difference of mean between the fine solver(dt={finedt}) and coarser(dt={dt}): {finemean - current_mean}")
            
        return finemean, meanresults
    


       