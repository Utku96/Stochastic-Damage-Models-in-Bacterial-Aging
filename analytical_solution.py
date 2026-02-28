import numpy as np
import math

class analy_sol:
    def __init__(self, x0, xc, tmax, r, eps, gam, sig, sigr, dt):
        self.x0 = x0
        self.xc = xc
        self.tmax = tmax
        self.r = r
        self.eps = eps
        self.gam = gam
        self.sig = sig
        self.sigr = sigr
        self.dt = dt
        self.epsh = self.eps - ((1/2)*self.sig**2) + (self.r*math.log(1+self.gam))
        self.sigh = ((self.sig**2)+(self.sigr**2 * math.log(1+self.gam)**2))**(1/2)
 
    def life_span_prob(self,t):
        numerator = math.log(self.xc / self.x0)
        denominator = (2 * math.pi * self.sigh**2 * t**3) ** 0.5
        exponent_numerator = (self.epsh * t - math.log(self.xc / self.x0)) ** 2
        exponent_denominator = 2 * self.sigh**2 * t
        exponent = - exponent_numerator / exponent_denominator
        return (numerator / denominator) * math.exp(exponent)

    
    def calculate(self):
        time_steps = [[0,0]]
        for i in range(1,int(self.tmax/self.dt)):
            time_steps.append([self.life_span_prob(i*self.dt),i*self.dt])
        return time_steps
    
    def mortality(self):
        deathprobtime = self.calculate()
        cum = np.array([[0,item[1]] for item in deathprobtime])
        cumx=0
        mortality = []
        for i in range(len(deathprobtime)):
            if cum[i][0] == 1:
                break
            else:
                cumx += deathprobtime[i][0]*self.dt
                cum[i][0] += cumx
        surv = [[1-item[0],item[1]] for item in cum]
        for i in range(len(surv)):
            if surv[i][0]<= 4.88e-05:
                surv = surv[:i]
                break
        for i in range(len(surv)):
            mortality.append([deathprobtime[i][0]/surv[i][0],surv[i][1]])
        return mortality

    def mort(self,lpd):


        cdf_values = np.zeros(len(lpd))
        time_values = np.zeros(len(lpd))
        cum = 0
        
        for i in range(len(lpd)):
            cum += lpd[i][0] * self.dt 
            
            cdf_values[i] = cum
            time_values[i] = lpd[i][1]
            if cum == 1:
                break
            
        return time_values, cdf_values
    

    def kl_divergence(self, deathtimessim, analyticalsol=None):
        if analyticalsol is None:
            analyticalsol = self.calculate()
        
        cdftime, cdfval = self.mort(analyticalsol)
        valid_idx = cdftime > 0
        if np.any(valid_idx):
            cdftime = cdftime[valid_idx]
            cdfval = cdfval[valid_idx]

        bin_width = 0.1
        global_min = np.min(deathtimessim)
        global_max = np.max(deathtimessim)
        
        edges = np.arange(global_min, global_max + bin_width, bin_width)

        hist_counts, _ = np.histogram(deathtimessim, bins=edges)
        P = hist_counts / np.sum(hist_counts)

     
        cdf_at_edges = np.interp(edges, cdftime, cdfval, left=0.0, right=1.0)
        
        Q = np.diff(cdf_at_edges)

   
        # Epsilon prevents log(0) or division by zero
        epsilon = 1e-12 
    
        valid_mask = P > 0
    
        kl_value = np.sum(P[valid_mask] * np.log(P[valid_mask] / (Q[valid_mask] + epsilon)))

        return kl_value, edges

    






                    

                
            

    

