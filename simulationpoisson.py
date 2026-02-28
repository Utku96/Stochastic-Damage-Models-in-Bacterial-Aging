import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import sys
import os

class FlexibleSimVectorized:
    def __init__(self, method, x0, xc, r, eps, gam, sig, sigr, dt, runnum, tmax, h0, smethod=None):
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

  
    def simulatepois(self, coupling_factor, optionaldt=None, xo=None, method="poisson"):
        dt = self.dt if optionaldt is None else optionaldt
        
        # Initialize state X
        if xo is not None:
            x = np.full(self.runnum, xo)
        else:
            x = np.full(self.runnum, self.x0)

        # Mother cell lineage: everyone starts at age 0
        agesincediv = np.zeros(self.runnum)
        deathtimes = np.full(self.runnum, np.nan)
        alive_mask = np.ones(self.runnum, dtype=bool)
        default_sig = np.full(self.runnum, self.sig)
        
        # --- 1. INITIALIZE THRESHOLDS ---

        if method == "poissonmin":
            active_thresholds = 0.23 - np.log(np.random.rand(self.runnum)) / self.r
        elif method == "detdiv":
            print("abc")
            active_thresholds = np.full(self.runnum,1/self.r)
        else:
            active_thresholds = -np.log(np.random.rand(self.runnum)) / self.r

        num_steps = int(self.tmax / dt)
        
        for step in range(num_steps):
            if not np.any(alive_mask):
                break

            # --- A. Determine R: Constant or Variable ---
            if self.smethod == "varr":
                current_r = self.r - coupling_factor * (x - self.x0)
                current_r = np.maximum(current_r, 0.001)
            else:
                current_r = np.full(self.runnum, self.r)

            # --- B. Check Division ---
            if self.smethod == "varr": ##Explain in chapter 5 (How to pick waiting times + damage dependent division)
                # --- STEP-WISE METHOD ---
                p_div = 1 - np.exp(-current_r * dt) 
                
                if method == "poissonmin": ##Thesis ekle + 2 methods veriffication, simulation check
                    # Refractory period check: only divide if age >= 0.23
                    can_div = (agesincediv >= 0.23) & alive_mask
                    div_condition = (np.random.rand(self.runnum) < p_div) & can_div
                else:
                    div_condition = (np.random.rand(self.runnum) < p_div) & alive_mask
                
                nt = div_condition.astype(int)
                
                # DIFFERENCE FROM SNIPPET 1: 
                # Resetting the clock is vital for mother-cell lineage tracking.
                agesincediv[div_condition] = 0 
                
            else:
                # --- LOCK-IN METHOD ---
                div_condition = (agesincediv >= active_thresholds) & alive_mask
                nt = div_condition.astype(int)
                
                if np.any(div_condition):
                    # Sample NEXT life cycle threshold
                    num_dividing = np.sum(div_condition)
                    
                    if method == "poissonmin":
                        new_wait_times = 0.23 - np.log(np.random.rand(num_dividing)) / self.r
                    else:
                        new_wait_times = -np.log(np.random.rand(num_dividing)) / self.r
                    
                    active_thresholds[div_condition] = new_wait_times
                    agesincediv[div_condition] = 0

            # Increment age for all living cells
            agesincediv[alive_mask] += dt

            # --- C. Calculate Parameters ---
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
                curr_gam = 0.01 + (1 - 0.01) / denom
            elif self.smethod == "varnoise":
                curr_sig = (self.sig * coupling_factor) / np.sqrt(x)
            elif self.smethod == "repair":
                curr_eps = self.eps - self.eps * (x**2 / (coupling_factor + x**2))

            # --- D. Update X ---
            Zt = np.random.normal(0, 1, self.runnum)
            term1 = np.exp(dt * (curr_eps - 0.5 * curr_sig**2) + curr_sig * (dt**0.5) * Zt)
            term2 = (1 + curr_gam)**nt
            x[alive_mask] = x[alive_mask] * term1[alive_mask] * term2[alive_mask]

            # --- E. Check Death ---
            damage_died = (x >= self.xc) & alive_mask

            # 2. Check for external killing (new)
            # Probability of death in dt is 1 - exp(-h0 * dt)
            p_ext_death = 1 - np.exp(-self.h0 * dt)
            external_died = (np.random.rand(self.runnum) < p_ext_death) & alive_mask

            # 3. Combine both mortality causes
            just_died = damage_died | external_died
            if np.any(just_died):
                current_time = (step + 1) * dt
                deathtimes[just_died] = current_time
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
        """dtlist1 = np.linspace(0.0011,0.009,50)
        dtlist2 = np.linspace(0.01,0.09,50)
        dtlist3 = np.linspace(0.1,1,50)
        dtlist = np.concat([dtlist1 , dtlist2 , dtlist3])"""
        dtlist = np.logspace(np.log10(10**-4), np.log10(0.1), num=100)        
        finesolver = FlexibleSimVectorized(self.method, self.x0, self.xc, self.r, self.eps, self.gam, self.sig, self.sigr, finedt, 2000, self.tmax, 0,self.smethod)
        finesolved = finesolver.simulatepois(1,method="poisson")
        finemean = np.mean(finesolved)
        
        meanresults = []
        for dt in dtlist:
            a = FlexibleSimVectorized(self.method, self.x0, self.xc, self.r, self.eps, self.gam, self.sig, self.sigr, dt, 200000, self.tmax, 0,self.smethod)
            sim_data = a.simulatepois(1)
            current_mean = np.mean(sim_data)
            meanresults.append([dt, current_mean])
            print(f"Difference of mean between the fine solver(dt={finedt}) and coarser(dt={dt}): {finemean - current_mean}")
            
        return finemean, meanresults
    
   
