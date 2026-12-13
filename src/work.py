
import numpy as np
import matplotlib.pyplot as plt
import time
import itertools as ti
import pandas as pd
import bisect
from collections import defaultdict
# Camera used -> https://www.robotshop.com/products/yahboom-yahboom-usb-industrial-ai-vision-camera-separate-camera?qd=f3c1473128dc16999d6625ff76df9b67
# Alternative option -> https://iflightrc.shop/products/racecam-mini-night-camera?v_id=variant_01KS6BBN1H4M5PK5X08CNQ18Q9


class workspace:
    
    def __init__(self, x_dim, y_dim, file: str,objectf : str, res): #initialization function

        self.x_dim = x_dim
        self.y_dim = y_dim
        self.res = res

        # Everything within the object is computed
        # All relevant data should be contained in object for easy acess

        df = pd.read_csv(file)

        


        # nx/ny signfies the number of grid cells.
        self.nx = int(x_dim / self.res)
        self.ny = int(y_dim / self.res)
        self.confidence = np.ones((self.nx, self.ny), dtype = float) * 0.5 # Confidence starts at 0.5
        self.confidenceVisFactor = self.confidence.copy()
        self.xc = np.arange(0, x_dim, self.res)

        self.yc = np.arange(0, y_dim, self.res)
        self.xx, self.yy = np.meshgrid(self.xc,self.yc, indexing = 'ij')
        z_vals = df['dsm_m'].to_numpy(dtype = float)
        # self.zz = np.zeros((self.nx, self.ny), dtype = float)
        self.zz = z_vals.reshape(self.ny, self.nx).T

        vis_factor = df['visual_factor'].to_numpy(dtype = float)
        self.visualFactor = vis_factor.reshape(self.ny, self.nx).T
         
        self.landClass = df['land_class'].to_numpy().reshape(self.ny, self.nx)

        self.relDist = np.zeros((self.nx, self.ny))

        self.ignoreThis = 0 # an imaginary line that tells the quadrotor which space has to be traversed

        self.initialEntropy = np.sum(self.shannonGrid())


        # Objects (or whatever tf we have to find):

        objs = pd.read_csv(objectf, usecols=['class', 'x_m', 'y_m','is_target'])

        self.landmarkfile = [[[snap(0, self.x_dim, self.res, line[i]), line[i]] if i == 1 else [snap(0, self.y_dim, self.res, line[i]), line[i]] if i==2 else line[i] for i in range(len(line))] for line in objs.values.tolist()] #ghetto elif list compenension
        self.landmarkfound = []



    def shannonGrid(self):
        p = np.clip(self.confidence, 1e-9, 1 - 1e-9)
        h = -p * np.log2(p)-(1-p)*np.log2(1-p)
        return h

# i genuinley have no idea what to do with objects_private

class camera:

    def __init__(self, fovx, fovy, variance, zref):
        self.fovx = fovx
        self.fovy = fovy
        self.variance = variance
        self.zref = zref

class gains:
    def __init__(self, kpx, kdx, kpy, kdy, kpz, kdz, kpyaw, kdyaw, kproll, kdroll, kppitch, kdpitch):
        # Outer loop 
        self.kpx = kpx
        self.kdx = kdx
        self.kpy = kpy
        self.kdy = kdy
        self.kpz = kpz
        self.kdz = kdz

        # Inner loop 
        self.kpyaw = kpyaw
        self.kdyaw = kdyaw
        self.kproll = kproll
        self.kdroll = kdroll
        self.kppitch = kppitch
        self.kdpitch = kdpitch

class waypoints:
    def __init__(self, state: list, cam: camera, maxheight: int, room: workspace, overlap: int):
        self.state = state
        
        self.cam = cam
        self.maxheight = maxheight
        self.overlap = overlap #meters
        self.room = room

        self.desired = (room.x_dim, room.y_dim)

        self.replan(first = True)

    def findSepX(self):
        fov_x, fov_y = calcfield(self.cam, self.maxheight)

        step = self.room.res  # or e.g. 0.1 for finer precision
        x_vals = np.arange(0, fov_x / 2, step)
        prb = vis_confidence(x_vals, 0, self.maxheight, self.cam)
        
        halff_fov = 0

        for k in zip(x_vals, prb):
            if k[1] < 0.95:
                halff_fov = k[0]
                break

        x_sep = max(halff_fov, self.room.res) #returns the highest argument

        return x_sep
        

    def calcWP(self):
        xinit = self.state[8]
        yinit = self.state[10]

        x_sep = self.findSepX()

        y_max = self.room.y_dim
        
        startTop = 0
                  
        calculated_x = (xinit + x * x_sep for x in ti.count())
        calculated_y = (0 if (y % 2) else self.room.y_dim for y in ti.count()) #might have to make this a bit more scaleable, let the qr pick up where it left off
                
        x_lst = list(ti.takewhile((lambda x : x < self.room.x_dim + 5), calculated_x))

                
        pointstmp = []

        for i, x_val in enumerate(x_lst):
            #parametrized
            if (i) % 2 == 0: #even
                yi, yf = 0, y_max #gets next element form the list
            else:
                yi, yf = y_max, 0

            pointstmp.append((x_val, yi))
            pointstmp.append((x_val, yf))

                

        self.points = pointstmp

        print(f"Next target: {pointstmp[0][0]},{pointstmp[0][1]}")

    def replan(self, first: bool = False):
        # Adaptive path planning, entropy reduction
        xinit = self.state[8]
        yinit = self.state[10]

        x_sep = self.findSepX()
        x_sep = 0 # set to 0 for now, use purley the goto information for planning

        y_max = self.room.y_dim

        if first:
            self.points = [(xinit, 0), (xinit, y_max)]
            return


        cols_underexposed = np.where(self.room.confidence.mean(axis = 1) <= 0.90)[0]

        next_cols = cols_underexposed[cols_underexposed > self.room.ignoreThis]

        if len(cols_underexposed) == 0 or len(next_cols) == 0:
            self.points = ["end"]
            return
        gotoX = next_cols[0]
        self.room.ignoreThis = gotoX

        xtarget = min(gotoX * self.room.res + x_sep, self.room.x_dim) #might have to get rid of the x_sep
        startTop = abs(yinit-self.room.y_dim) > abs(yinit-0)
        
            #parametrized
        if startTop: #even
            yi, yf = 0, y_max #gets next element form the list
        else:
            yi, yf = y_max, 0


        if xtarget > self.room.x_dim + 5:
            self.points = ["end"]
            return

        self.points = [(xtarget, yi), (xtarget, yf)]

    def next(self, tol = 2):
        if not self.points:
            return None
        xnow = self.state[8]
        ynow = self.state[10]

        fallback = (self.room.x_dim, self.room.y_dim)

        # if self.points == []:
        #     return fallback

        if self.points == ["end"]:
            return None

        xtarget, ytarget = self.points[0]

        if (abs(xnow - xtarget) < tol) and abs(ynow - ytarget) < tol:
            # has reached the desired position
            reached = self.points.pop(0)
            print(f"Reached {int(reached[0])}, {int(reached[1])}")
            totalEntropy = np.sum(W1.shannonGrid()) # not the cleanest implementation, but it gets the job done
            entropyReduction = abs(totalEntropy - W1.initialEntropy)

            print(f"Entropy Reduction: {entropyReduction}")


            if not self.points:
                self.replan()
        return self.points[0] if self.points != ["end"] else None







def body2NED(yaw, pitch, roll, vector_body):

    """Converts between realative (body) and absolute headings (NED)"""

    # Probably a redundant function

    # vector_body defines the vector that is in the body frame. look in the image in /docs for more information

    y = np.deg2rad(yaw)
    p = np.deg2rad(pitch)
    r = np.deg2rad(roll)


    _R = np.array([[np.cos(y)*np.cos(p), np.cos(y)*np.sin(r)*np.sin(p)-np.cos(r)*np.sin(y), np.sin(r)*np.sin(y)+np.cos(r)*np.cos(y)*np.sin(p)],
              [np.cos(p)*np.sin(y), np.cos(p)*np.cos(y)+np.sin(r)*np.sin(y)*np.sin(p), -np.cos(y)*np.sin(r)+np.cos(r)*np.sin(y)*np.sin(p)],
              [-np.sin(p), np.cos(p)*np.sin(r), np.cos(p)*np.cos(r)]])

    #_R is your rotation matrix, just need to figure out how the vector relates to yaw, pitch, and roll
    # your vector represnts the axis of yaw, pitch, and roll (x y z respectivley)
    # NED output is an absolute position

    vector_body = np.array(vector_body).reshape(3,1)
    res_NED =  _R @ vector_body
    #to go the other way, just use the transpose of R

    return res_NED



def vis_confidence(x_i, y_i, z_t, camera_c): # z_t is the quadrotor height, 

    """Viginette function, measurement model confidence distribution"""

    p_max = 0.99

    p_ci = p_max * np.exp(- (x_i ** 2 + y_i ** 2) / (2*camera_c.variance)) * (camera_c.zref / (camera_c.zref + np.abs(z_t - camera_c.zref))) # Given equation

    p_scaled = 0.5 + 0.5 * p_ci # Scales probablility to within [0.5,1]. I think this is what he wants?

    return p_scaled


def update_A(stateVectorX, input, motionParams, omega_r): # takes in a x_dot akin to the one in the overleaf doc. 12 rows

    """Finds your x_dot, so that you can add it to your state space model.
    Accepts (12,) or (N, 12). Returns (12,) or (N, 12)."""

    

    # allow scalar-state calls and batched calls through the same function
    single = (stateVectorX.ndim == 1) # Make sure to leave this in, keeps things working
    X = np.atleast_2d(stateVectorX)          # (N, 12)

    # need to find the jacobian to make an actual "A" matrix, as our system is nonlinear
    # set the _dot values instead of copying for readability putposes
    # input is a tuple, could be a list

    g, m, l, i_xx, i_yy, i_zz, j_r, k_f, k_m = map(motionParams.get, ['g', 'm', 'l', 'i_xx', 'i_yy', 'i_zz', 'j_r', 'k_f', 'k_m'])

    u1 = input[0]
    u2 = input[1]
    u3 = input[2]
    u4 = input[3]

    roll = X[:,0]
    pitch = X[:,2]
    yaw = X[:,4]

    phi_dot = X[:,1]
    theta_dot = X[:,3]
    psi_dot = X[:,5]
    z_dot = X[:,7]
    x_dot = X[:,9]
    y_dot = X[:,11]

    cr = np.cos(roll)
    cp = np.cos(pitch)
    cy = np.cos(yaw)
    sr = np.sin(roll)
    sp = np.sin(pitch)
    sy = np.sin(yaw)

    phi_2dot = (theta_dot * psi_dot * (i_yy - i_zz) - j_r * theta_dot * omega_r + u2) / i_xx
    
    theta_2dot = (phi_dot * psi_dot * (i_zz - i_xx) + j_r * phi_dot * omega_r + u3) / i_yy

    psi_2dot = (phi_dot * theta_dot * (i_xx - i_yy) + u4) / i_zz
    
    z_2dot = g - u1 / m * (cr * cp)
    
    x_2dot = -u1 / m * (cr * sp * cy + sr * sy)
    
    y_2dot = u1 / m * (cy * sr - cr * sy * sp)

    result = np.array([phi_dot, phi_2dot, theta_dot, theta_2dot, psi_dot, psi_2dot, z_dot, z_2dot, x_dot, x_2dot, y_dot, y_2dot]).T

    return result[0] if single else result


def jacobian(x, u, params, omega_r):

    """Take the Jacobian of the state vecotor. Using the euler backward difference formula.
    Performed by passing the entire matrix to update_A"""

    n = len(x)
    A = np.zeros((n, n))
    j_dt = 1e-6

    x_minus = np.tile(x,(n,1))
    for i in range(n):
        x_minus[i,i] -= j_dt

    f_current = update_A(x, u, params, omega_r)
    f_minus = update_A(x_minus, u, params, omega_r)

    for i in range(n):
        A[:, i] = (f_current - f_minus[i])/j_dt


    # OLD IMPLEMENTATION (for reference)

    # f_current = update_A(x, u, params, omega_r)

    # for i in range(n):
    #     x_minus = x.copy()
    #     x_minus[i] -= j_dt
    #     f_minus = update_A(x_minus, u, params, omega_r)     
    #     A[:, i] = (f_current - f_minus) / (j_dt)

    return A



def EKF(x_est, P, u, measurement, Q, R, H, params, omega_r, dt):

    """Extended Kalman Filter implementation. With reference to class notes, P is sigma, and measurement z."""

    # 1. PREDICTION UPDATE

    # Predict state
    x_pred = x_est + update_A( #returns the change in each variable.
        x_est, u, params, omega_r
    ) * dt

    # Calculate Jacobian
    A = jacobian(x_est, u, params, omega_r)
    # Convert to discrete-time Jacobian
    F = np.eye(12) + A * dt

    # Predicted covariance
    Sp = F @ P @ F.T + Q

    # 2. MEASUREMENT UPDATE

    # Predicted measurement
    h_x = H @ x_pred

    # Innovation
    innovation = measurement - h_x

    # Kalman gain

    # Innovation covariance
    S = H @ Sp @ H.T + R # what does this do???

    K = np.linalg.solve(S, H @ Sp).T # implementation using linalg.solve method


    # K = Sp @ H.T @ np.linalg.inv(H @ Sp @ H.T + R) #implementation from textbook, does the same thing as above

    # Correct state
    x_new = x_pred + K @ innovation


    # Correct covariance (Joseph form) higher compute time than textbook but is more numerically robust

    I = np.eye(12)

    S_new = ((I - K @ H) @ Sp @ (I - K @ H).T + K @ R @ K.T)

    return x_new, S_new

def calcfield(camera_c, height_arg):
    field_xdirec = 2*height_arg*np.tan(np.deg2rad(camera_c.fovx)/2) #how many meters the camera can see in the horizontal direction, ect.
    field_ydirec = 2*height_arg*np.tan(np.deg2rad(camera_c.fovy)/2)
    return (field_xdirec, field_ydirec)

def snap(minimum, maximum, resolution, myVal):
    myGrid = list(range(minimum, maximum, resolution))
    v = bisect.bisect_right(myGrid, myVal)
    if v == 0:
        return myGrid[0]
    elif v == len(myGrid):
        return myGrid[-1]
    else:
        return min(myGrid[v-1], myGrid[v], key = lambda gridval: abs(gridval-myVal))

def camera_ft(state_vec, workspace_c: workspace, camera_c, covariance):
    """Camera footprint size and probablility calculator. Rectangular footprint"""
    # Note: do NOT try to factor pitch & roll into implementation.

    height = state_vec[6]
    x_pos = state_vec[8]
    y_pos = state_vec[10]
    yaw = state_vec[4]

    # Calculate relative local field, then superimpose that onto the workspace

    field_x, field_y = calcfield(camera_c, height)

    halfx = int(field_x/2)
    halfy = int(field_y/2)

    xvals = np.arange(-halfx, +halfx, workspace_c.res)
    yvals = np.arange(-halfy, +halfy, workspace_c.res)

    xvv, yvv = np.meshgrid(xvals, yvals, indexing = 'ij')

    c_yaw = np.cos(yaw)
    s_yaw = np.sin(yaw)


    # Same rotation method used as on quiz 3, not considering trapezoidal footprint due to complexity and other factors.
    # Can do same thing with a transformation matrix


    x_rot = c_yaw * xvv - s_yaw * yvv
    y_rot = s_yaw * xvv + c_yaw * yvv


    # The matrix for graph rotation 

    x_world = x_rot + x_pos
    y_world = y_rot + y_pos
    
    sref = 1 #want more than 68% of our estimates to be within 1 meter
    csum = (covariance[6,6] + covariance[8,8] + covariance [10,10]) #camera pose error propagation
    pose_mod = np.exp(0.5*csum/sref**2) # 1 is the reference variance (sigma^2 = 1, sigma = 1), .5 taken from the gaussian pdf
    prb = vis_confidence(xvv, yvv, height, camera_c) * pose_mod #calculates confidence for each cell, a confidence map for the relative frame

    
    
    ix = np.rint((x_world) / workspace_c.res).astype(np.int32)
    iy = np.rint((y_world) / workspace_c.res).astype(np.int32)

    valid = (ix >= 0) & (ix < workspace_c.nx) & (iy >= 0) & (iy < workspace_c.ny) #finds the cells that are valid, so we dont add up a bunch of 0s

    np.maximum.at(workspace_c.confidence, (ix[valid], iy[valid]), prb[valid]) # Max fusion, as required by the assignment
    vf = workspace_c.visualFactor[ix[valid], iy[valid]] 
    np.maximum.at(workspace_c.confidenceVisFactor, (ix[valid], iy[valid]), prb[valid] * vf) # Accounts for visual factor


    flst = workspace_c.landmarkfile
        
    workspace_c.landmarkfound = [
        item for item in flst
        if workspace_c.confidenceVisFactor[
            int(item[1][0]/workspace_c.res),int(item[2][0]/workspace_c.res)
        ] >= 0.8 
        and item[3] == 1]
    
    # Check the confidence at each point in the file list using a list comprehension
    # Round position and use interger division to see if it is the correct spot
    # Assume that any point given by the objects private file is valid
    

    workspace_c.relDist[ix[valid], iy[valid]] = height - workspace_c.zz[ix[valid], iy[valid]]

    return halfx #separation for camera


def controller(xd, yd, zd, yawd, states, params, GAINS):
    #----OUTER LOOP----#
    ax = GAINS.kpx * (xd - states[8]) - GAINS.kdx * states[9]    # desired x accel (PD)
    ay = GAINS.kpy * (yd - states[10]) - GAINS.kdy * states[11]  # desired y accel (PD)
    rolld = np.clip((-np.sin(states[4]) * ax + np.cos(states[4]) * ay) / params['g'], -0.3, 0.3)
    pitchd = np.clip(-(np.cos(states[4]) * ax + np.sin(states[4]) * ay) / params['g'], -0.3, 0.3)


    #----INNER LOOP----#
    u1 = params['m'] * (params['g'] - (GAINS.kpz * (zd - states[6]) - GAINS.kdz * states[7]))
    u2 = params['i_xx'] * (GAINS.kproll * (rolld - states[0]) - GAINS.kdroll * states[1])
    u3 = params['i_yy'] * (GAINS.kppitch * (pitchd - states[2]) - GAINS.kdpitch * states[3])
    u4 = params['i_zz'] * (GAINS.kpyaw * np.arctan2(np.sin(yawd - states[4]), np.cos(yawd - states[4])) - GAINS.kdyaw * states[5])

    return np.array([u1, u2, u3, u4])


# "just use claude" - H. Li (2026)


start_time = time.time()
    
# Initial Variable declarations

params = {
    'g' : 9.81, #m/s2
    'm' : 0.65, #kg
    'l' : 0.225, #moment arm len - meters
    'i_xx' : 0.0086, #roll moment of inertia kg*m^2
    'i_yy' : 0.0086, #pitch moment of inertia
    'i_zz' : 0.0172, #yaw moment of inertia
    'j_r' : 3.7404e-5, #rotor rotational inertia
    'k_f' : 3.13e-5, #thrust coeff
    'k_m' : 9e-7, #moment/drag coeff
}


initial_cnds = {
    'roll' : 0, # in radians
    'roll_d' : 0,
    'pitch' : 0.0,
    'pitch_d' : 0,
    'yaw' : 0,
    'yaw_d' : 0,
    'z' : 15,
    'z_d' : 0,
    'x' : 0,
    'x_d' : 0,
    'y' : 0,
    'y_d' : 0,
}
    #test


#yawd = np.deg2rad(275)

yawd = 0

# I/O, interface with objects

C1 = camera(fovx=81.8, fovy=66, variance=30, zref=35)
W1 = workspace(240, 180, "terrain.csv", "objects_private.csv", 2)
GAINS = gains(kpx=3, kdx=7, kpy=3, kdy=7, kpz=28.013, kdz=14.465, kpyaw=150.0, kdyaw=17.146, kproll=150.0, kdroll=17.146, kppitch=150.0, kdpitch=17.146)

# Initial state estimation uncertainty, initial Sigma
P = np.eye(12) * 0.1

# Process noise covariance (discrete-time)
Q = np.eye(12) * 0.0001

# Measurement noise covariance matrix
r = 0.0025 # measurement noise covariance
R = np.eye(6) * r

# Measurement matrix
H = np.zeros((6, 12))

# What is getting measured (IMU & GPS)?
H[0, 0] = 1 # roll - Index 0
H[1, 2] = 1 # pitch - Index 2
H[2,4] = 1 # yaw - Index 4
H[3, 8] = 1   # X-position - Index 8
H[4, 10] = 1  # Y-position - Index 10
H[5, 6] = 1   # Z-position - Index 6

dt = 0.05

omegaR = 0

# idk wtf zref and variance_cam are supposed to be
durationSeconds = 1500

timeArr = np.arange(0, durationSeconds, dt) # (ti, tf, dt). Makes an array of time values

# replaced by x_true (the actual drone state in your simulation) and x_est (the drone state estimated by the EKF).
# x = np.array(list(initial_cnds.values()))
x_true = np.array(list(initial_cnds.values()), dtype=float)
x_est = x_true.copy()





# Logs for comparing actual and estimated states
x_true_log = np.zeros((len(timeArr), 12))
x_est_log = np.zeros((len(timeArr), 12))

# Use positive hover thrust for initial control input
u = np.array([params['m'] * params['g'], 0, 0, 0]) # Control this

zd = 35

wp = waypoints(x_est, C1, zd, W1, 2)


stepsdone = len(timeArr) #counter-intuitive but we change it later

for t in range(len(timeArr)):
    
    wp.state = x_est # makes it so the waypoints can track the state

    target = wp.next()

    if target is None: # is checks if the two objects point to the same memory location
        print(f"Simulation finisihed early, quadrotor took {timeArr[t]} seconds")
        stepsdone = t
        break;
    else:
        xd, yd = target

    

    u = controller(xd, yd, zd, yawd, x_est, params, GAINS)

    
    x_true = x_true + update_A( #update position
        x_true, u, params, omegaR
    ) * dt + np.random.multivariate_normal(
        np.zeros(12), Q
    )

    
    measurement = H @ x_true + np.random.multivariate_normal( #noise
        np.zeros(6), R
    )

    
    x_est, P = EKF( # P is covariance. should probably be 'S' to allign with the notes
        x_est, P, u, measurement,
        Q, R, H, params, omegaR, dt
    )



    camera_ft(x_est, W1, C1, P)


    
    x_true_log[t] = x_true #base camera measurement off of true or estimate?
    x_est_log[t] = x_est

    

    #create grid around x, + 50% FOV to either side


x_true_log = x_true_log[:stepsdone] # cuts down the arrays
x_est_log = x_est_log[:stepsdone]


total_time = time.time() - start_time
avg_conf = np.mean(W1.confidence)


print(f"Average Confidence: {avg_conf}")
print(f"Simulation took {total_time} seconds")



plt.figure()
plt.imshow(W1.confidence.T,
           extent = (0, W1.x_dim, 0, W1.y_dim),
           interpolation = 'nearest',
           origin = 'lower',
           cmap = 'plasma',
           aspect = 'equal')
plt.colorbar(label = 'Confidence')
plt.title('Default Confidence Function')
plt.xlabel('X-Position')
plt.ylabel('Y-Position')


plt.figure()
plt.imshow(W1.confidenceVisFactor.T,
           extent = (0, W1.x_dim, 0, W1.y_dim),
           interpolation = 'nearest',
           origin = 'lower',
           cmap = 'plasma',
           aspect = 'equal')
plt.colorbar(label = 'Confidence')
plt.title('Confidence Function with Visual Factor')
plt.xlabel('X-Position')
plt.ylabel('Y-Position')

plt.figure()
plt.imshow(W1.zz.T,
           extent = (0,W1.x_dim,0 , W1.y_dim),
           interpolation = 'nearest',
           origin = 'lower',
           cmap = 'viridis',
           aspect = 'equal')
plt.colorbar(label = 'Height')
plt.title('DSM')
plt.xlabel('X-Position')
plt.ylabel('Y-Position')

plt.figure()
plt.imshow(W1.relDist.T,
           extent = (0,W1.x_dim, 0, W1.y_dim),
           interpolation = 'nearest',
           origin = 'lower',
           cmap = 'Greys',
           aspect = 'equal')
plt.colorbar(label = 'UAV Camera Depth (m)')
plt.title('Quadrotor Perspective')
plt.xlabel('X-Position')
plt.ylabel('Y-Position')


mrk = W1.landmarkfound
statedict = defaultdict(list)

for item in W1.landmarkfound:
    cls = item[0]                                # hashable class string
    x_m = item[1][1]                             # original x in metres
    y_m = item[2][1]                             # original y in metres
    statedict[cls].append((x_m, y_m))


ax = plt.gca()                                   # or use the axes from your imshow figure
for cls, pts in statedict.items():
    xs, ys = zip(*pts)                           # unzips list of (x, y) into two tuples
    ax.scatter(xs, ys, marker='D', label=cls)

ax.legend()

plt.show()

print(W1.landmarkfound)
