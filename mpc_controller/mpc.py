from pythonfmu import Fmi2Slave, Fmi2Causality, Real
import casadi as ca
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EVMPC_FULL")


class EVMPC(Fmi2Slave):
    author = "hello world"
    description = "Full MPC-based controller with gas and brake pedal outputs"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Vehicle constants
        self.m = 1500  # Mass [kg]
        self.r = 0.3  # Wheel radius [m]
        self.g = 9.81  # Gravity [m/s²]
        self.eta = 0.9  # Motor efficiency
        self.rho = 1.225  # Air density [kg/m³]
        self.Cd = 0.3  # Drag coefficient
        self.A = 2.2  # Frontal area [m²]
        self.Cr = 0.015  # Rolling resistance coefficient
        self.V_batt = 360  # Battery voltage [V]
        self.Q_batt = 50 * 3600  # Battery capacity [As]

        # Torque/pedal conversion parameters
        self.max_motor_torque = 400.0  # Maximum motor torque [Nm]
        self.max_brake_torque = 800.0  # Maximum brake torque [Nm]

        # MPC parameters
        self.N = 15  # Prediction horizon
        self.dt = 0.2  # Time step [s]

        # Cost weights
        self.alpha = 1.0  # Power consumption weight
        self.beta = 1.0  # Speed tracking weight
        self.gamma = 10.0  # Slip penalty weight
        self.delta = 8.0  # Curve penalty weight
        self.epsilon = 12.0  # Torque penalty weight
        self.zeta = 10.0  # Roughness penalty weight

        # Internal state storage - Initialize all internal states
        self._v = 0.0
        self._x = 0.0
        self._soc = 0.8
        self._slope = 0.0
        self._friction = 1.0
        self._curvature = 0.0
        self._roughness = 0.0
        self._gas_pedal = 0.0
        self._brake_pedal = 0.0

        self.v = 0.0
        self.x = 0.0
        self.soc = 0.8
        self.slope = 0.0
        self.friction = 1.0
        self.curvature = 0.0
        self.roughness = 0.0
        self.gas_pedal = 0.0
        self.brake_pedal = 0.0
        # Target speed profile (can be made more sophisticated)
        self.target_speed = 15.0  # [m/s]

        # Register FMU variables - IMPORTANT: Register all variables before accessing them
        self.register_variable(Real("v", causality=Fmi2Causality.input, start=0.0))
        self.register_variable(Real("x", causality=Fmi2Causality.input, start=0.0))
        self.register_variable(Real("soc", causality=Fmi2Causality.input, start=0.8))
        self.register_variable(Real("slope", causality=Fmi2Causality.input, start=0.0))
        self.register_variable(Real("friction", causality=Fmi2Causality.input, start=1.0))
        self.register_variable(Real("curvature", causality=Fmi2Causality.input, start=0.0))
        self.register_variable(Real("roughness", causality=Fmi2Causality.input, start=0.0))

        self.register_variable(Real("gas_pedal", causality=Fmi2Causality.output, start=0.0))
        self.register_variable(Real("brake_pedal", causality=Fmi2Causality.output, start=0.0))

        # Initialize MPC variables
        self.mpc_initialized = False
        self.opt_vars = None
        self.constraints = None
        self.cost = None
        self.param_syms = None

        logger.info("EVMPC FMU initialized with variable registration")

    def _prepare_mpc(self):
        """Prepare the MPC optimization problem"""
        try:
            # Symbolic parameters
            slope = ca.MX.sym('slope')
            mu = ca.MX.sym('mu')
            kappa = ca.MX.sym('kappa')
            R = ca.MX.sym('R')
            v_ref = ca.MX.sym('v_ref')

            def dynamics_fn(state, T_motor, T_brake):
                v, x, soc = state[0], state[1], state[2]

                # Net torque (motor - brake)
                T_net = T_motor - T_brake

                # Forces
                F_drive = T_net / self.r
                F_gravity = self.m * self.g * ca.sin(slope)
                F_drag = 0.5 * self.rho * self.Cd * self.A * v ** 2
                F_roll = self.Cr * self.m * self.g * ca.cos(slope)

                # Dynamics
                a = (F_drive - F_gravity - F_drag - F_roll) / self.m
                v_next = ca.fmax(0, v + a * self.dt)  # Prevent negative speed
                x_next = x + v * self.dt + 0.5 * a * self.dt ** 2

                # Energy consumption (only for positive motor torque)
                P_motor = ca.fmax(0, T_motor * v) / self.eta
                E = P_motor * self.dt
                soc_next = soc - E / (self.V_batt * self.Q_batt)

                return ca.vertcat(v_next, x_next, soc_next)

            # Optimization variables
            opt_vars = []
            constraints = []
            cost = 0

            # Initial state
            Xk = ca.MX.sym('X0', 3)
            opt_vars += [Xk]

            for k in range(self.N):
                # Control inputs: motor torque and brake torque
                T_motor_k = ca.MX.sym(f'T_motor_{k}')
                T_brake_k = ca.MX.sym(f'T_brake_{k}')
                Xk_next = ca.MX.sym(f'X_{k + 1}', 3)
                opt_vars += [T_motor_k, T_brake_k, Xk_next]

                # Dynamics constraint
                Xk_pred = dynamics_fn(Xk, T_motor_k, T_brake_k)
                constraints += [Xk_next - Xk_pred]

                # Current states
                v_k = Xk[0]
                soc_k = Xk[2]

                # Cost components
                # Speed tracking
                speed_error = (v_k - v_ref) ** 2

                # Energy consumption
                power_consumption = (T_motor_k * v_k) / self.eta

                # Penalties for road conditions
                slip_penalty = (1 - mu) * (T_motor_k ** 2 + T_brake_k ** 2)
                curve_penalty = kappa * v_k ** 2
                rough_penalty = R * v_k ** 2

                # Torque usage penalties (encourage smooth control)
                torque_penalty = 0.1 * (T_motor_k ** 2 + T_brake_k ** 2)

                # SOC penalty (avoid deep discharge)
                soc_penalty = ca.fmax(0, 0.2 - soc_k) ** 2 * 100

                cost += self.beta * speed_error + \
                        self.alpha * power_consumption + \
                        self.gamma * slip_penalty + \
                        self.delta * curve_penalty + \
                        self.zeta * rough_penalty + \
                        self.epsilon * torque_penalty + \
                        soc_penalty

                Xk = Xk_next

            self.opt_vars = ca.vertcat(*opt_vars)
            self.constraints = ca.vertcat(*constraints)
            self.cost = cost
            self.param_syms = [slope, mu, kappa, R, v_ref]
            self.mpc_initialized = True

            logger.info("MPC optimization problem prepared successfully")

        except Exception as e:
            logger.error(f"Failed to prepare MPC: {e}")
            self.mpc_initialized = False
            raise

    def _get_input_safe(self, name, default):
        """Safely get input value with proper error handling"""
        try:
            # Only try to get real values if the variable is registered
            if hasattr(self, '_vars') and name in [var.name for var in self._vars]:
                value = self.get_real(name)
                setattr(self, f'_{name}', value)
                return value
            else:
                # Use cached value or default
                return getattr(self, f'_{name}', default)
        except Exception as e:
            logger.warning(f"Failed to get input {name}: {e}")
            # Return cached value or default
            return getattr(self, f'_{name}', default)

    def _set_output_safe(self, name, value):
        """Safely set output value with proper error handling"""
        try:
            # Ensure value is within valid range
            value = max(0.0, min(1.0, float(value)))
            self.set_real(name, value)
            setattr(self, f'_{name}', value)
        except Exception as e:
            logger.warning(f"Failed to set output {name}: {e}")

    def _torque_to_pedal(self, T_motor, T_brake):
        """Convert torque commands to pedal positions [0, 1]"""
        gas_pedal = max(0.0, min(1.0, T_motor / self.max_motor_torque))
        brake_pedal = max(0.0, min(1.0, T_brake / self.max_brake_torque))
        return gas_pedal, brake_pedal

    def _solve_mpc(self, v0, x0, soc0, slope, mu, kappa, R, v_ref):
        """Solve MPC optimization"""
        if not self.mpc_initialized:
            raise RuntimeError("MPC not initialized")

        try:
            # Initial state
            X0 = [v0, x0, soc0]

            # Initial guess
            guess = X0 + [50.0, 0.0, *X0] * self.N  # Small motor torque, no brake

            # Variable bounds
            n_vars = len(guess)
            lbx = [-ca.inf] * n_vars
            ubx = [ca.inf] * n_vars

            # Set bounds for variables
            for k in range(self.N):
                base_idx = 3 + k * 5  # 3 initial states + k * (2 torques + 3 states)

                # Motor torque bounds
                lbx[base_idx] = 0.0
                ubx[base_idx] = self.max_motor_torque

                # Brake torque bounds
                lbx[base_idx + 1] = 0.0
                ubx[base_idx + 1] = self.max_brake_torque

                # State bounds
                lbx[base_idx + 2] = -2.0  # min speed (small reverse)
                ubx[base_idx + 2] = 50.0  # max speed
                lbx[base_idx + 4] = 0.05  # min SOC
                ubx[base_idx + 4] = 1.0  # max SOC

            # Substitute parameters
            cost_sub = ca.substitute(self.cost, self.param_syms, [slope, mu, kappa, R, v_ref])
            constraints_sub = ca.substitute(self.constraints, self.param_syms, [slope, mu, kappa, R, v_ref])

            # Solve
            nlp = {'x': self.opt_vars, 'f': cost_sub, 'g': constraints_sub}
            opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.max_iter': 50}
            solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

            sol = solver(x0=guess, lbx=lbx, ubx=ubx, lbg=0, ubg=0)

            if solver.stats()['success']:
                sol_values = sol['x'].full().flatten()
                T_motor = float(sol_values[3])
                T_brake = float(sol_values[4])
                return T_motor, T_brake
            else:
                raise RuntimeError("Optimization failed")

        except Exception as e:
            logger.warning(f"MPC failed: {e}")
            raise

    def setup_experiment(self, start_time: float):
        """Setup experiment - called before initialization"""
        logger.info(f"Setup experiment at t={start_time}")
        try:
            # Initialize outputs to safe values
            self._set_output_safe("gas_pedal", 0.0)
            self._set_output_safe("brake_pedal", 0.0)
        except Exception as e:
            logger.warning(f"Failed to set initial outputs in setup_experiment: {e}")
        return True

    def enter_initialization_mode(self):
        """Enter initialization mode"""
        logger.info("Enter initialization mode")
        try:
            # Ensure all outputs are set to safe values
            self._set_output_safe("gas_pedal", 0.0)
            self._set_output_safe("brake_pedal", 0.0)
        except Exception as e:
            logger.warning(f"Failed to initialize outputs: {e}")
        return True

    def exit_initialization_mode(self):
        """Exit initialization mode - prepare MPC here"""
        logger.info("Exit initialization mode")
        try:
            # Prepare MPC after all variables are properly initialized
            if not self.mpc_initialized:
                self._prepare_mpc()

            # Ensure outputs are set to safe values
            self._set_output_safe("gas_pedal", 0.0)
            self._set_output_safe("brake_pedal", 0.0)

            logger.info("Successfully exited initialization mode")
        except Exception as e:
            logger.error(f"Failed to exit initialization mode: {e}")
            # Set safe outputs even if MPC preparation fails
            try:
                self._set_output_safe("gas_pedal", 0.0)
                self._set_output_safe("brake_pedal", 0.0)
            except:
                pass
            return False
        return True

    def do_step(self, current_time: float, step_size: float):
        """Main simulation step"""
        try:
            # Get inputs safely
            v0 = self._get_input_safe("v", 0.0)
            x0 = self._get_input_safe("x", 0.0)
            soc0 = self._get_input_safe("soc", 0.8)
            slope = self._get_input_safe("slope", 0.0)
            mu = self._get_input_safe("friction", 1.0)
            kappa = self._get_input_safe("curvature", 0.0)
            R = self._get_input_safe("roughness", 0.0)

            # Adaptive target speed based on conditions
            base_target = self.target_speed
            if soc0 < 0.3:
                base_target *= 0.8  # Reduce speed when low SOC
            if kappa > 0.1:
                base_target *= 0.7  # Reduce speed in curves
            if mu < 0.7:
                base_target *= 0.6  # Reduce speed on slippery roads

            v_ref = base_target

            # Initialize control outputs
            gas_pedal = 0.0
            brake_pedal = 0.0

            if self.mpc_initialized:
                try:
                    # Solve MPC
                    T_motor, T_brake = self._solve_mpc(v0, x0, soc0, slope, mu, kappa, R, v_ref)
                    # Convert to pedal positions
                    gas_pedal, brake_pedal = self._torque_to_pedal(T_motor, T_brake)
                except Exception as e:
                    logger.warning(f"MPC failed, using fallback controller: {e}")
                    # Simple fallback controller
                    speed_error = v_ref - v0
                    if speed_error > 1.0 and soc0 > 0.2:
                        gas_pedal = min(1.0, speed_error / 10.0)
                        brake_pedal = 0.0
                    elif speed_error < -1.0:
                        gas_pedal = 0.0
                        brake_pedal = min(1.0, abs(speed_error) / 10.0)
                    else:
                        gas_pedal = 0.0
                        brake_pedal = 0.0
            else:
                # Use simple fallback controller if MPC not initialized
                logger.warning("MPC not initialized, using simple controller")
                speed_error = v_ref - v0
                if speed_error > 1.0 and soc0 > 0.2:
                    gas_pedal = min(1.0, speed_error / 10.0)
                    brake_pedal = 0.0
                elif speed_error < -1.0:
                    gas_pedal = 0.0
                    brake_pedal = min(1.0, abs(speed_error) / 10.0)

            # Smooth the outputs
            alpha = 0.7
            self._gas_pedal = alpha * self._gas_pedal + (1 - alpha) * gas_pedal
            self._brake_pedal = alpha * self._brake_pedal + (1 - alpha) * brake_pedal

            # Set outputs safely
            self._set_output_safe("gas_pedal", self._gas_pedal)
            self._set_output_safe("brake_pedal", self._brake_pedal)

            logger.info(f"t={current_time:.2f}s: v={v0:.2f}, target={v_ref:.2f}, "
                        f"soc={soc0:.3f}, gas={self._gas_pedal:.3f}, brake={self._brake_pedal:.3f}")

        except Exception as e:
            logger.error(f"Critical error in do_step: {e}")
            # Always try to set safe outputs
            self._set_output_safe("gas_pedal", 0.0)
            self._set_output_safe("brake_pedal", 0.0)

        return True