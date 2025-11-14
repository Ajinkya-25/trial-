from pythonfmu import Fmi2Slave, Fmi2Causality, Real
import math

class controller(Fmi2Slave):
    author = "Tejas Kasture"
    description = "Instant Response PID controller for Electric Vehicle Speed - Indian Road Conditions"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Inputs
        self.target_speed = 15.0  # Setpoint speed in km/h
        self.current_speed = 0.0  # Measured speed in km/h
        self.road_condition = 0.0  # Road condition input (0=good, 1=bad road/pothole)
        self.vehicle_acceleration = 0.0  # Current acceleration (for disturbance detection)
        self.road_grade = 0.0  # Road slope/grade percentage

        # Outputs
        self.throttle_output = 0.0  # Output throttle signal (0 to 1)
        self.adjusted_target_speed = 15.0  # Speed adjusted for road conditions

        # Internal PID terms
        self.integral = 0.0
        self.prev_error = 0.0

        # Adaptive PID gains based on road conditions
        self.kp_normal = 1.2  # Increased for faster response
        self.ki_normal = 0.25
        self.kd_normal = 0.08

        self.kp_rough = 0.6  # Still responsive but more conservative
        self.ki_rough = 0.12
        self.kd_rough = 0.04

        # Current active gains
        self.kp = self.kp_normal
        self.ki = self.ki_normal
        self.kd = self.kd_normal

        # Anti-windup limits
        self.integral_max = 8.0  # Reduced for faster response
        self.integral_min = -8.0

        # Deadband
        self.deadband = 0.3  # Reduced for more sensitivity

        # INSTANT RESPONSE PARAMETERS
        self.emergency_brake_threshold = 0.6  # Road condition above this triggers instant braking
        self.speed_breaker_threshold = 0.5  # Speed breaker detection threshold
        self.pothole_threshold = 0.7  # Deep pothole threshold

        # Instant speed limits (applied immediately)
        self.instant_speed_pothole = 8.0  # Instant limit for potholes
        self.instant_speed_breaker = 5.0  # Instant limit for speed breakers
        self.instant_speed_rough = 20.0  # Instant limit for rough roads

        # Emergency throttle limits
        self.emergency_throttle_limit = 0.2  # Maximum throttle during emergency
        self.brake_throttle = 0.0  # Complete throttle cut for severe conditions

        # Previous road condition for change detection
        self.prev_road_condition = 0.0
        self.road_condition_change_rate = 0.0

        # Instant response flags
        self.emergency_mode = False
        self.instant_brake_active = False

        # Recovery parameters (faster recovery)
        self.recovery_speed = 2.0  # Speed of recovery (higher = faster)
        self.min_recovery_time = 1.0  # Minimum time before starting recovery

        # Speed limits for different road conditions
        self.speed_limit_pothole = 15.0
        self.speed_limit_speed_breaker = 10.0
        self.speed_limit_rough_road = 25.0

        # Comfort and safety parameters
        self.max_deceleration = -4.0  # Increased for emergency situations
        self.max_acceleration = 2.5  # Slightly increased for recovery

        # Simplified disturbance detection (for instant response)
        self.disturbance_detected = False
        self.disturbance_timer = 0.0
        self.recovery_timer = 0.0

        # Register variables
        self.register_variable(Real("current_speed", causality=Fmi2Causality.input))
        self.register_variable(Real("target_speed", causality=Fmi2Causality.input))
        self.register_variable(Real("road_condition", causality=Fmi2Causality.input))
        self.register_variable(Real("vehicle_acceleration", causality=Fmi2Causality.input))
        self.register_variable(Real("road_grade", causality=Fmi2Causality.input))
        self.register_variable(Real("throttle_output", causality=Fmi2Causality.output))
        self.register_variable(Real("adjusted_target_speed", causality=Fmi2Causality.output))

    def detect_instant_road_hazard(self, step_size):
        """Instant detection of road hazards with immediate response"""
        # Calculate rate of change in road condition
        if step_size > 0:
            self.road_condition_change_rate = (self.road_condition - self.prev_road_condition) / step_size

        # INSTANT DETECTION CONDITIONS
        sudden_road_deterioration = self.road_condition_change_rate > 2.0  # Rapid change in road condition
        severe_road_condition = self.road_condition > self.emergency_brake_threshold
        extreme_negative_accel = self.vehicle_acceleration < -3.5  # Vehicle already slowing due to obstacle

        # EMERGENCY MODE ACTIVATION (INSTANT)
        if (sudden_road_deterioration or severe_road_condition or extreme_negative_accel):
            self.emergency_mode = True
            self.disturbance_detected = True
            self.disturbance_timer = 0.0
            self.recovery_timer = 0.0

            # Instant brake for severe conditions
            if self.road_condition > self.pothole_threshold or extreme_negative_accel:
                self.instant_brake_active = True

        # Update timers
        if self.emergency_mode or self.disturbance_detected:
            self.disturbance_timer += step_size

            # Check for recovery conditions (faster recovery)
            if (self.disturbance_timer > self.min_recovery_time and
                    self.road_condition < 0.2 and
                    abs(self.vehicle_acceleration) < 1.0):
                self.recovery_timer += step_size

                # Quick recovery
                if self.recovery_timer > 2.0:  # Reduced from 3.0
                    self.emergency_mode = False
                    self.instant_brake_active = False
                    self.disturbance_detected = False
                    self.disturbance_timer = 0.0
                    self.recovery_timer = 0.0

        # Store previous road condition
        self.prev_road_condition = self.road_condition

    def calculate_instant_target_speed(self):
        """Calculate target speed with instant adjustments"""
        base_target = self.target_speed

        # INSTANT SPEED ADJUSTMENTS (no gradual changes)
        if self.instant_brake_active or self.road_condition > self.pothole_threshold:
            # Severe pothole or emergency - instant severe reduction
            self.adjusted_target_speed = min(base_target, self.instant_speed_pothole)

        elif self.road_condition > self.speed_breaker_threshold:
            # Speed breaker - instant moderate reduction
            self.adjusted_target_speed = min(base_target, self.instant_speed_breaker)

        elif self.road_condition > 0.2:
            # Rough road - instant mild reduction
            self.adjusted_target_speed = min(base_target, self.instant_speed_rough)

        else:
            # Good road conditions
            if self.recovery_timer > 0:
                # Fast recovery to normal speed
                recovery_factor = min(1.0, self.recovery_timer * self.recovery_speed)
                self.adjusted_target_speed = (self.instant_speed_rough * (1 - recovery_factor) +
                                              base_target * recovery_factor)
            else:
                self.adjusted_target_speed = base_target

        # Additional instant adjustments for vehicle behavior
        if self.vehicle_acceleration < -2.0:
            # Vehicle is already decelerating due to obstacle
            current_reduction = min(5.0, abs(self.vehicle_acceleration) * 2)
            self.adjusted_target_speed = max(3.0, self.adjusted_target_speed - current_reduction)

        # Grade compensation (instant)
        if abs(self.road_grade) > 2.0:
            grade_factor = 1.0 - (abs(self.road_grade) * 0.03)  # More aggressive for instant response
            self.adjusted_target_speed *= max(0.6, grade_factor)

        # Ensure minimum safe speed
        self.adjusted_target_speed = max(3.0, self.adjusted_target_speed)

    def calculate_instant_pid_gains(self):
        """Instantly adapt PID gains based on road conditions"""
        if self.emergency_mode or self.road_condition > 0.4:
            # Instant switch to conservative gains
            self.kp = self.kp_rough
            self.ki = self.ki_rough
            self.kd = self.kd_rough
        else:
            # Fast return to aggressive gains during recovery
            if self.recovery_timer > 0:
                recovery_factor = min(1.0, self.recovery_timer * 2.0)  # 2x faster recovery
                self.kp = self.kp_rough * (1 - recovery_factor) + self.kp_normal * recovery_factor
                self.ki = self.ki_rough * (1 - recovery_factor) + self.ki_normal * recovery_factor
                self.kd = self.kd_rough * (1 - recovery_factor) + self.kd_normal * recovery_factor
            else:
                self.kp = self.kp_normal
                self.ki = self.ki_normal
                self.kd = self.kd_normal

    def calculate_instant_throttle_limit(self):
        """Calculate instant throttle limits"""
        if self.instant_brake_active:
            return self.brake_throttle  # Complete throttle cut

        elif self.emergency_mode:
            return self.emergency_throttle_limit  # Severe reduction

        elif self.road_condition > 0.5:
            # Instant proportional reduction
            return max(0.1, 1.0 - (self.road_condition * 0.8))

        elif self.vehicle_acceleration > self.max_acceleration:
            return 0.7  # Quick throttle reduction for excessive acceleration

        else:
            return 1.0  # Full throttle available

    def do_step(self, current_time: float, step_size: float) -> bool:
        # INSTANT road hazard detection
        self.detect_instant_road_hazard(step_size)

        # INSTANT target speed calculation
        self.calculate_instant_target_speed()

        # INSTANT PID gain adaptation
        self.calculate_instant_pid_gains()

        # Calculate error based on instantly adjusted target
        error = self.adjusted_target_speed - self.current_speed

        # Reduced deadband for emergency situations
        current_deadband = self.deadband
        if self.emergency_mode:
            current_deadband *= 0.3  # Much more sensitive during emergencies

        if abs(error) < current_deadband:
            error = 0.0

        # Integral term with aggressive anti-windup for emergencies
        self.integral += error * step_size

        # Instant integral reset for emergencies
        if self.instant_brake_active:
            self.integral = 0.0  # Complete reset
        elif self.emergency_mode and self.disturbance_timer < 0.5:
            self.integral *= 0.2  # Aggressive reduction

        self.integral = max(self.integral_min, min(self.integral_max, self.integral))

        # Derivative term
        if step_size > 0:
            derivative = (error - self.prev_error) / step_size
        else:
            derivative = 0.0

        # PID output calculation
        output = self.kp * error + self.ki * self.integral + self.kd * derivative

        # Apply INSTANT throttle limits
        instant_throttle_limit = self.calculate_instant_throttle_limit()
        self.throttle_output = max(0.0, min(instant_throttle_limit, output))

        # Enhanced static friction compensation (but respect emergency limits)
        if self.current_speed < 2.0 and self.adjusted_target_speed > 2.0:
            if not self.emergency_mode:
                min_throttle = 0.4  # Increased for better start
                self.throttle_output = max(self.throttle_output, min_throttle)
            else:
                # Reduced minimum during emergencies
                min_throttle = 0.1
                self.throttle_output = max(self.throttle_output, min_throttle)

        # Fast recovery throttle progression
        if self.recovery_timer > 0 and not self.emergency_mode:
            # Quick throttle recovery
            recovery_factor = min(1.0, self.recovery_timer * 1.5)  # 1.5x faster
            max_throttle_recovery = 0.3 + (0.7 * recovery_factor)
            # Only limit if we're still in recovery phase
            if recovery_factor < 1.0:
                self.throttle_output = min(self.throttle_output, max_throttle_recovery)

        # Store current error for next iteration
        self.prev_error = error

        return True

    def set_road_condition(self, condition):
        """Set road condition (0=perfect, 1=very bad)"""
        self.road_condition = max(0.0, min(1.0, condition))

    def set_target_speed(self, speed):
        """Method to dynamically adjust target speed"""
        self.target_speed = max(0.0, speed)

    def reset_controller(self):
        """Reset internal states"""
        self.integral = 0.0
        self.prev_error = 0.0
        self.emergency_mode = False
        self.instant_brake_active = False
        self.disturbance_detected = False
        self.disturbance_timer = 0.0
        self.recovery_timer = 0.0
        self.prev_road_condition = 0.0
        self.road_condition_change_rate = 0.0