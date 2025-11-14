from pythonfmu import Fmi2Slave, Fmi2Causality, Real
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EVMPC_PEDALS")


class EVMPC(Fmi2Slave):
    author = "hello world"
    description = "MPC controller with gas and brake pedal outputs"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.v = 0.0
        self.x = 0.0
        self.soc = 0.8
        self.gas_pedal = 0.0
        self.brake_pedal = 0.0
        # Register input variables
        self.register_variable(Real("v", causality=Fmi2Causality.input, start=0.0))
        self.register_variable(Real("x", causality=Fmi2Causality.input, start=0.0))
        self.register_variable(Real("soc", causality=Fmi2Causality.input, start=0.8))

        # Register output variables - gas and brake pedals (0-1)
        self.register_variable(Real("gas_pedal", causality=Fmi2Causality.output, start=0.0))
        self.register_variable(Real("brake_pedal", causality=Fmi2Causality.output, start=0.0))

        # Internal storage
        self._v = 0.0
        self._x = 0.0
        self._soc = 0.8
        self._gas_pedal = 0.0
        self._brake_pedal = 0.0

        # Control parameters
        self.target_speed = 15.0  # Target speed in m/s
        self.max_speed = 25.0  # Maximum allowed speed
        self.min_soc = 0.2  # Minimum SOC threshold

        logger.info("EVMPC pedal controller initialized")

    def do_step(self, current_time: float, step_size: float):
        """Calculate gas and brake pedal positions based on speed and SOC"""
        try:
            # Get input values safely
            try:
                v = self.get_real("v")
                self._v = v
            except Exception as e:
                logger.debug(f"Could not get 'v': {e}, using cached value {self._v}")
                v = self._v

            try:
                x = self.get_real("x")
                self._x = x
            except Exception as e:
                logger.debug(f"Could not get 'x': {e}, using cached value {self._x}")
                x = self._x

            try:
                soc = self.get_real("soc")
                self._soc = soc
            except Exception as e:
                logger.debug(f"Could not get 'soc': {e}, using cached value {self._soc}")
                soc = self._soc

            # Calculate speed error
            speed_error = self.target_speed - v

            # Initialize pedal values
            gas_pedal = 0.0
            brake_pedal = 0.0

            # Speed control logic
            if v > self.max_speed:
                # Emergency braking if too fast
                brake_pedal = min(1.0, (v - self.max_speed) / 5.0)
                gas_pedal = 0.0
            elif speed_error > 0.5:
                # Need to accelerate
                if soc > self.min_soc:
                    # Have enough battery, use gas pedal
                    gas_pedal = min(1.0, speed_error / 10.0)
                    # SOC factor - reduce gas if SOC is low
                    soc_factor = max(0.1, (soc - self.min_soc) / (1.0 - self.min_soc))
                    gas_pedal *= soc_factor
                else:
                    # Low SOC - minimal acceleration
                    gas_pedal = min(0.2, speed_error / 20.0)
                brake_pedal = 0.0
            elif speed_error < -0.5:
                # Need to decelerate
                brake_pedal = min(1.0, abs(speed_error) / 10.0)
                gas_pedal = 0.0
            else:
                # Speed is close to target - coast
                gas_pedal = 0.0
                brake_pedal = 0.0

            # Apply gentle smoothing to avoid abrupt changes
            smoothing_factor = 0.8
            self._gas_pedal = smoothing_factor * self._gas_pedal + (1 - smoothing_factor) * gas_pedal
            self._brake_pedal = smoothing_factor * self._brake_pedal + (1 - smoothing_factor) * brake_pedal

            # Ensure values are in [0, 1] range
            self._gas_pedal = max(0.0, min(1.0, self._gas_pedal))
            self._brake_pedal = max(0.0, min(1.0, self._brake_pedal))

            # Set outputs
            self.set_real("gas_pedal", self._gas_pedal)
            self.set_real("brake_pedal", self._brake_pedal)

            logger.info(f"t={current_time:.2f}s: v={v:.2f} m/s, soc={soc:.3f}, "
                        f"gas={self._gas_pedal:.3f}, brake={self._brake_pedal:.3f}")

        except Exception as e:
            logger.error(f"Error in do_step: {e}")
            try:
                self.set_real("gas_pedal", 0.0)
                self.set_real("brake_pedal", 0.0)
            except:
                pass

        return True

    def setup_experiment(self, start_time: float):
        logger.info(f"Setup experiment at t={start_time}")
        return True

    def enter_initialization_mode(self):
        logger.info("Enter initialization mode")
        return True

    def exit_initialization_mode(self):
        logger.info("Exit initialization mode")
        return True