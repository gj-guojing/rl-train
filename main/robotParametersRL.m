% Walking Robot Parameters -- Reinforcement Learning
% Copyright 2020 The MathWorks, Inc.

%% Model parameters
% Mechanical
density = 5000;
if ~exist('actuatorType','var')
    actuatorType = 1;
end
world_damping = 1e-3;
world_rot_damping = 5e-2;
                    
% Contact/friction parameters
contact_stiffness = 500;
contact_damping = 50;
mu_k = 0.7;
mu_s = 0.9;
mu_vth = 0.01;
contact_point_radius = 1e-4;

% dimensions
leg_radius = 1;
lower_leg_length = 20;
mid_leg_length = 20;
upper_leg_length = 20;
ball_radius = 2;
dim = 100;
thickness = 1;

g = 9.80665;      

% Joint parameters
joint_damping = 1;
joint_stiffness = 0;
motion_time_constant = 0.01;
joint_limit_stiffness = 1e4;
joint_limit_damping = 10;

%% Reinforcement Learning (RL) parameters
Ts = 0.025; % Agent sample time
Tf = 10;    % Simulation end time
        
% Scaling factor for RL action [-1 1]
max_torque = 30;

% Initial conditions
% h = 20;     % Hip height [cm]
% init_height = foot_z + h + ...
%               torso_z/2 + torso_offset_z + height_plane/2;
init_height = lower_leg_length + mid_leg_length + upper_leg_length/2;
vx0 = 0;    % Initial X linear velocity [m/s]
vy0 = 0;    % Initial Y linear velocity [m/s]
wx0 = 0;    % Initial X angular velocity [rad/s]
wy0 = 0;    % Initial Y angular velocity [rad/s]
% Initial foot positions [m]
leftinit =  [0;0;0];
rightinit = [0;0;0];

% % Calculate initial joint angles
% init_angs_L = zeros(1,2);
% theta = legInvKin(upper_leg_length/100,lower_leg_length/100,-leftinit(1),leftinit(3));
% % Address multiple outputs
% if size(theta,1) == 2
%    if theta(1,2) < 0
%       init_angs_L(1) = theta(2,1);
%       init_angs_L(2) = theta(2,2);
%    else
%       init_angs_L(1) = theta(1,1);
%       init_angs_L(2) = theta(1,2);
%    end
% end
% init_angs_R = zeros(1,2);
% theta = legInvKin(upper_leg_length/100,lower_leg_length/100,-rightinit(1),rightinit(3));
% % Address multiple outputs
% if size(theta,1) == 2
%    if theta(1,2) < 0
%       init_angs_R(1) = theta(2,1);
%       init_angs_R(2) = theta(2,2);
%    else
%       init_angs_R(1) = theta(1,1);
%       init_angs_R(2) = theta(1,2);
%    end
% end