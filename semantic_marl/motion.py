"""
Drone motion model, copied from MARVEL (utils/motion_model.py, MIT license), plus the heading
interpolation that MARVEL keeps inside its worker.

Compute the allowable heading for a drone given its current state and desired trajectory.

This function determines the achievable heading change based on the drone's current position,
final position, current heading, desired heading, current velocity, and maximum yaw rate.

Args:
    current_position (numpy.ndarray): Current (x, y) coordinates of the drone.
    final_position (numpy.ndarray): Target (x, y) coordinates of the drone.
    theta_current (float): Current heading angle in degrees.
    theta_desired (float): Desired heading angle in degrees.
    v_current (float): Current velocity of the drone.
    omega_max (float): Maximum yaw rate in degrees per second.

Returns:
    float: The achievable heading angle in the range [0, 360) degrees, 
           considering the drone's kinematic constraints.
"""
import math
import numpy as np

def normalize_angle(angle):
    """Normalize the angle to the range [0, 360) degrees."""
    return angle % 360

def compute_allowable_heading(current_position, final_position, theta_current, 
                           theta_desired, v_current, omega_max):
    
    x_current, y_current = current_position
    x_final, y_final = final_position

    # Calculate target heading based on current and final positions
    theta_target = math.degrees(math.atan2(y_final - y_current, x_final - x_current))
    theta_target = normalize_angle(theta_target)
    
    # Calculate the desired change in heading
    delta_theta_desired = normalize_angle(theta_desired) - normalize_angle(theta_current)
    
    # Normalize the desired change to the range [-180, 180]
    if delta_theta_desired > 180:
        delta_theta_desired -= 360
    elif delta_theta_desired < -180:
        delta_theta_desired += 360
    
    # Calculate time to achieve desired heading change
    t_desired_yaw = abs(delta_theta_desired) / omega_max
    
    # Calculate the distance to the final position
    distance_to_final = np.linalg.norm(final_position - current_position)
    
    # Calculate the time to reach the final position
    t_travel = distance_to_final / v_current
    
    # Check if the desired heading change is achievable within the travel time
    if t_desired_yaw <= t_travel:
        return normalize_angle(theta_desired)
    else:
        # Calculate the achievable heading change within the maximum yaw rate and travel time
        delta_theta_achievable = t_travel * omega_max
        theta_achievable = theta_current + math.copysign(delta_theta_achievable, delta_theta_desired)
        return normalize_angle(theta_achievable)


def smooth_heading_change(prev_heading, heading, steps):
    """Intermediate headings (shortest rotation) ending exactly at `heading` (MARVEL worker)."""
    prev_heading = prev_heading % 360
    heading = heading % 360
    diff = heading - prev_heading
    if abs(diff) > 180:
        diff = diff - 360 if diff > 0 else diff + 360
    out = [(prev_heading + i * diff / steps) % 360 for i in range(1, steps)]
    out.append(heading)
    return out
