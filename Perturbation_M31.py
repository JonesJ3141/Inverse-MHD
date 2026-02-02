
import numpy as np
import uncertainties 
from uncertainties import ufloat
from uncertainties.umath import sin,cos
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy import integrate
import matplotlib.image as mpimg

#%%Parameters with 1sigma
nphis = 200
#parameters
#in degrees
p0deg = np.array([ufloat(-13,2),ufloat(-19,1.5),ufloat(-11,1.5),ufloat(-8,1.5)])
p2deg = np.array([ufloat(-2,6),ufloat(-2,6),ufloat(-2,6),ufloat(-2,6)])
B2deg = np.array([ufloat(-43,3.5),ufloat(-43,3.5),ufloat(-43,3.5),ufloat(-43,3.5)])

#in radians
p0 = p0deg*(np.pi/180)
p2 = p2deg*(np.pi/180)
B2 = B2deg*(np.pi/180)


phis = np.linspace(0,2*np.pi,nphis)

#in radians per metre^2, units cancel immediately
R0 = np.array([ufloat(83,3.5),ufloat(96,4.5),ufloat(115,4.5),ufloat(99,3)])
R2 = np.array([ufloat(45,5),0,0,0])

#in kilometres per second
vKm = np.array([(239.8+235.6)/2,(251.8+253.0)/2,(266.8),(265.2)])

#in kiloparsecs per Gigayear
v = vKm*1.022

#in kiloparsecs
radii = np.linspace(7, 13, 4)
#h from Table 3 of Fletcher et al. h[0] = h[1] for simplicity
h = np.array([0.55,0.55,0.9,1.3])



#in per gigayear
omg = (v/radii)
#setting omg to omgR
#List of interesting values for OmgB and conclusions
#Corotation Radius of 16kpc gives OmgB = 17 however this gives -ve TTC's almost everywhere
#Above OmgB = 22, the average values of TTC's are positive in each ring (with errors)
#Above OmgB = 23, all Beta's are positive
#Above OmgB = 28, all Alpha's (and thus TTC's) are positive, however the magnitude is small
#Around OmgB = 35 we see closer to the expected magnitudes
#omg -= 38
#omg = np.zeros(4)
#in per gigayear per kiloparsec
DrOmg = np.array([-1.886, -0.914191, -0.891404, -0.742453])



#in per centimetres^3, units cancel immediately
#can use newer more accurate ne from 2025 paper
n = np.array([0.028,0.032,0.035,0.021])


#New Functions with the inclusion of the cos(i) term at the end
i = np.cos(75*np.pi/180)
def Br(r,phi):
    return (R0[r]*sin(p0[r]) + R2[r]*sin(p2[r])*cos(2*(phis[phi]-B2[r])))*(i/(1.62*n[r]*h[r]))

def DpBr(r,phi):
    return -(R2[r]*sin(p2[r])*sin(2*(phis[phi]-B2[r])))*(2*i/(1.62*n[r]*h[r]))

def D2pBr(r,phi):
    return -(R2[r]*sin(p2[r])*cos(2*(phis[phi]-B2[r])))*(4*i/(1.62*n[r]*h[r]))

def Bp(r,phi):
    return (R0[r]*cos(p0[r]) + R2[r]*cos(p2[r])*cos(2*(phis[phi]-B2[r])))*(i/(1.62*n[r]*h[r]))

def DpBp(r,phi):
    return -(R2[r]*cos(p2[r])*sin(2*(phis[phi]-B2[r])))*(2*i/(1.62*n[r]*h[r]))

def D2pBp(r,phi):
    return -(R2[r]*cos(p2[r])*cos(2*(phis[phi]-B2[r])))*(4*i/(1.62*n[r]*h[r]))

#########################

def AlphaBeta(OmgB=None,FrozenIn=True):
    
    omg = (v/radii) 
    if OmgB !=None:
        FrozenIn = False
        omg -= OmgB


    if FrozenIn == True:
        omg = np.zeros(4)
    

    #%%Functions of coefficients
    rcase = 'no_r'
    
    #Does not depent on r-treatment
    def G(r,phi):
        return -(np.pi*Bp(r, phi))/(2*h[r])
    
    def H(r,phi,rcase=rcase):
        x1 = D2pBr(r, phi)/(radii[r]**2)
        x2 = (np.pi**2 * Br(r, phi))/(4*h[r]**2)
        x3 = Br(r,phi)/(radii[r]**2)
        x4 = (2*DpBp(r,phi))/(radii[r]**2)
        if rcase == 'no_r':
            return x1-x2
        elif rcase == 'no_drb':
            return x1-x2-x3-x4
    
    def I(r,phi,rcase=rcase):
        x1 = DpBr(r, phi)/(radii[r]**2)
        x2 = Bp(r,phi)/(radii[r]**2)
        if rcase == 'no_r':
            return x1
        elif rcase == 'no_drb':
            return x1-x2
    
    #Does not depend on r-treatment
    def J(r,phi):
        return omg[r]*DpBr(r, phi)
    
    #Does not depend on r-treatment
    def K(r,phi):
        return (np.pi*Br(r, phi))/(2*h[r])
    
    def L(r,phi,rcase=rcase):
        x1 = DpBp(r, phi)/(radii[r]**2)
        x2 = (np.pi**2 *Bp(r, phi))/(4*h[r]**2)
        x3 = Bp(r,phi)/(radii[r]**2)
        x4 = (2*DpBr(r,phi))/(radii[r]**2)
        if rcase == 'no_r':
            return x1-x2
        elif rcase == 'no_drb':
            return x1-x2-x3+x4
    
    #Does not depend on r-treatment
    def M(r,phi):
        x1 = omg[r]*DpBp(r,phi)
        x2 = radii[r]*DrOmg[r]*Br(r, phi)
        return x1-x2
    
    #%%Perturbation Theory Approach
    #Average values
    Ibar = np.tile(0.000000000000000,4)
    Hbar = np.tile(0.000000000000000,4)
    
    idummy = np.tile(0.000000000000000,(len(radii),len(phis)))
    hdummy = np.tile(0.000000000000000,(len(radii),len(phis)))
    
    
    for r in np.arange(0,len(radii)):
        for phi in np.arange(0,len(phis)):
            idummy[r,phi] = I(r,phi).n 
            hdummy[r,phi] = ((H(r, phi)-(G(r, phi)*L(r, phi))/(K(r, phi)))).n
        
        Ibar[r] = (1/(2*np.pi)) * integrate.trapezoid(idummy[r,:],dx=((2*np.pi)/len(phis)))
        Hbar[r] = (1/(2*np.pi)) * integrate.trapezoid(hdummy[r,:],dx=((2*np.pi)/len(phis)))
        
    Eps = Ibar/Hbar
    
    def X(r,phi):
        if abs(Ibar[r]) > 1e-30:
            return I(r, phi)/Ibar[r]
        else:
            return 0
    
    def Y(r,phi):
        return ((H(r, phi)-(G(r, phi)*L(r, phi))/(K(r, phi))))/Hbar[r]
    
    def Z(r,phi):
        return (J(r, phi) - (G(r, phi)*M(r, phi))/(K(r, phi)))/Hbar[r]
    
    Beta0 = np.tile(0.000000000000000,(len(radii),len(phis)))
    Beta0Unc = np.tile(0.000000000000000,(len(radii),len(phis)))
    
    for r in np.arange(0,len(radii)):
        for phi in np.arange(0,len(phis)):
            Beta0[r,phi] = (Z(r, phi)/Y(r, phi)).n 
            Beta0Unc[r,phi] = (Z(r, phi)/Y(r, phi)).s
    
            
    def BetaNext(BetaPrev):
        BNext = np.tile(0.000000000000000,(len(radii),len(phis)))
        BNextUnc = np.tile(0.000000000000000,(len(radii),len(phis)))
        
        for r in np.arange(0,len(radii)):
            diff = BetaPrev[r,:]  
            Diff = np.gradient(diff)
            
            for phi in np.arange(0,len(phis)):
                BNext[r,phi] = (-(X(r, phi)/Y(r, phi)) * Diff[phi]).n
                BNextUnc[r,phi] = (-(X(r, phi)/Y(r, phi)) * Diff[phi]).s
    
        return BNext,BNextUnc 
    
    Beta1, Beta1Unc = BetaNext(Beta0)
    Beta2, Beta2Unc = BetaNext(Beta1)
    #Beta = sum over i eps^i Betai
    
    #ß, α
    
    BetaM31 = np.tile(0.000000000000000,(len(radii),len(phis)))
    BetaM31Unc = np.tile(0.000000000000000,(len(radii),len(phis)))
    
    AlphaM31 = np.tile(0.000000000000000,(len(radii),len(phis)))
    AlphaM31Unc = np.tile(0.000000000000000,(len(radii),len(phis)))
    
    for r in np.arange(0,len(radii)):
        for phi in np.arange(0,len(phis)):
            b = ufloat(Beta0[r,phi],Beta0Unc[r,phi]) + Eps[r]*ufloat(Beta1[r,phi],Beta1Unc[r,phi]) + (Eps[r]**2)*ufloat(Beta2[r,phi],Beta2Unc[r,phi])
            a = (M(r, phi) - L(r, phi)*b)/(K(r, phi))
            
            BetaM31[r,phi] = b.n
            BetaM31Unc[r,phi] = b.s 
            
            AlphaM31[r,phi] = a.n 
            AlphaM31Unc[r,phi] = a.s

    return AlphaM31, AlphaM31Unc, BetaM31, BetaM31Unc



#%%Beta Plot
def BetaPlot(B,BUnc):
    plt.ion()
    rs, ps = B.shape
    for r in np.arange(0,rs):
        plt.errorbar(phis,B[r,:],BUnc[r,:],alpha=0.5)
        plt.ylim(0,B.max()+BUnc.max())
        plt.xlim(0,2*np.pi)
        plt.xlabel(r'$\phi$')
        plt.ylabel(r'$\beta$ in kpc$^2$ Gyr$^{-1}$')
        plt.title(r'$\beta$ in M31'.format(radii[r]))
        plt.legend(['7 kpc','9 kpc','11 kpc','13 kpc'])

    plt.plot(phis,B[0,:],lw=3,color='blue')
    plt.plot(phis,B[1,:],lw=3,color='yellow')
    plt.plot(phis,B[2,:],lw=3,color='green')
    plt.plot(phis,B[3,:],lw=3,color='red')


#%%Alpha PLot

def AlphaPlot(A,AUnc):
    plt.ion()
    rs, ps = A.shape
    for r in np.arange(0,rs):
        plt.errorbar(phis,A[r,:],AUnc[r,:],alpha=0.5)
        plt.ylim(0,A.max()+AUnc.max())
        plt.xlim(0,2*np.pi)
        plt.xlabel(r'$\phi$')
        plt.ylabel(r'$\alpha$ in kpc Gyr$^{-1}$')
        plt.title(r'$\alpha$ in M31'.format(radii[r]))
        plt.legend(['7 kpc','9 kpc','11 kpc','13 kpc'])

    plt.plot(phis,A[0,:],lw=3,color='blue')
    plt.plot(phis,A[1,:],lw=3,color='yellow')
    plt.plot(phis,A[2,:],lw=3,color='green')
    plt.plot(phis,A[3,:],lw=3,color='red')

#%%polar plot
def Polar(Array,title=None,label=None):
    r = []
    theta = []
    a = []
    rs, ps = Array.shape
    for i in np.arange(1,ps):
        for j in np.arange(0,rs):
            r.append(radii[j])
            theta.append(phis[i])
            if Array[j,i] >=0:
                a.append(Array[j,i])
            else:
                a.append(-1e-10)

    #area = np.array(a)*10
    colors = np.array(a)


    fig = plt.figure(dpi=150)
    ax = fig.add_subplot(projection='polar')
    c = ax.scatter(theta, r,c=colors, cmap='Reds', alpha=1)#,s=area)
    ax.set_rorigin(0)
    ax.set_theta_zero_location('N')
    ax.set_title(title)
    ax.set_yticks(radii)
    ax.set_xticks([0])
    plt.colorbar(c,label=label)
    plt.show()

#Average Values
def Av(Array,ArrayUnc):
    rs, ps = Array.shape
    A = np.zeros(rs)
    AUnc = np.zeros(rs)

    for r in np.arange(0,rs):
        for phi in np.arange(0,ps):
            A[r] += Array[r,phi]
            if ArrayUnc != None:
                AUnc[r] += ArrayUnc[r,phi]


    A /= nphis
    AUnc /= nphis

    if ArrayUnc != None:
        plt.errorbar(radii,A,AUnc,ls = 'dotted')
    
    plt.scatter(radii,A)
    
    plt.xlabel('radius in kpc')
    plt.ylim(0,A.max()+AUnc.max())
    plt.show()

#Axisymmetric Background
def Ax(AB):
    Data = np.zeros(4)
    DataUnc = np.zeros(4)
    if AB == 'A':
        for r in np.arange(0,4):
            d = -((2*h[r])/np.pi) * radii[r] *DrOmg[r] * (sin(p0[r])**2)
            Data[r] = d.n
            DataUnc[r] = d.s
        plt.scatter(radii,Data)
        plt.errorbar(radii,Data,DataUnc)
        plt.ylabel(r'$\alpha$ in kpc Gyr$^{-1}$')
        plt.xlabel(r'radius $r$ in kpc')
        plt.ylim(0,max(Data+DataUnc)*1.1)
        plt.show()

    if AB == 'B':
        for r in np.arange(0,4):
            d = ((2*h[r]**2)/(np.pi**2)) * radii[r] * DrOmg[r] * sin(2*p0[r])
            Data[r] = d.n
            DataUnc[r] = d.s
        plt.scatter(radii,Data)
        plt.errorbar(radii,Data,DataUnc)
        plt.ylabel(r'$\beta$ in kpc Gyr$^{-2}$')
        plt.xlabel(r'radius $r$ in kpc')
        plt.ylim(0,max(Data+DataUnc)*1.1)
        plt.show()



        
def TestPlot(func,separate=False,unc=True,error=True):
    #func is a function of r and phi
    Test = np.tile(0.000000000000000,(len(radii),len(phis)))
    TestUnc = np.tile(0.000000000000000,(len(radii),len(phis)))
        
    for r in np.arange(0,len(radii)):
        for phi in np.arange(0,len(phis)):
            if unc ==True:        
                Test[r,phi] = (func(r,phi)).n 
                TestUnc[r,phi] = (func(r,phi)).s 
            else:
                Test[r,phi] = func(r,phi)
            
         
    if separate ==True:
        if error == False:
            for r in np.arange(0,len(radii)):
                plt.plot(phis,Test[r,:])
                plt.xlabel(r'$\phi$')
                plt.title(r'Plot of {} at $r$={}'.format(func,radii[r]))        
                plt.show()
        
        else:
            for r in np.arange(0,len(radii)):
                plt.errorbar(phis,Test[r,:],TestUnc[r,:])
                plt.xlabel(r'$\phi$')
                plt.title(r'Plot of {} at $r$={}'.format(func,radii[r]))        
                plt.show()
        
    else:
        
        if error == False:
            for r in np.arange(0,len(radii)):
                plt.plot(phis,Test[r,:])
                plt.xlabel(r'$\phi$')
                plt.title(r'Plot of {}'.format(func))   
            plt.show()
                
        else:
            for r in np.arange(0,len(radii)):
                plt.errorbar(phis,Test[r,:],TestUnc[r,:])
                plt.xlabel(r'$\phi$')
                plt.title(r'Plot of {} at $r$={}'.format(func,radii[r]))        
            plt.show()
    

#%%Justification of use of perturbation theory

def Criterion(r,phi):
    x0 = (np.pi**2)/4
    x1 = (Br(r,phi)**2) + (Bp(r,phi)**2)
    x2 = abs(Br(r, phi))
    x3 = abs(DpBr(r,phi) - Bp(r,phi))
    return x0*(x1/(x2*x3))

#h^2/r^2 is of order 0.001 so this condition holds strongly!!!

#Plots of average Alpha and Beta as functions of OmegaB
def ABOmg():
    omgb = np.arange(0,81)
    Abar = np.zeros([len(radii),len(omgb)])
    Bbar = np.zeros([len(radii),len(omgb)])
    Arange = np.zeros([len(radii),len(omgb)])
    Brange = np.zeros([len(radii),len(omgb)])

    for o in np.arange(0,len(omgb)):
        a, au, b, bu = AlphaBeta(OmgB=omgb[o])
        for r in np.arange(0,len(radii)):
            Abar[r,o] = a[r,:].mean()
            Bbar[r,o] = b[r,:].mean()
            Arange[r,o] = a[r,:].max() - a[r,:].min()
            Brange[r,o] = b[r,:].max() - b[r,:].min()

        print(o)

    return Abar, Bbar, Arange, Brange
