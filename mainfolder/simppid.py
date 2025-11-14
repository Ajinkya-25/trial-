from pythonfmu import Fmi2Causality, Fmi2Slave, Real


class VelocityControl(Fmi2Slave):
    """Simple velocity controller that applies throttle below 100, brake otherwise"""

    author = "helloworld"
    description = "Basic velocity controller"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Current velocity (input)
        self.velocity = 0.0

        # Control signals (outputs)
        self.throttle = 0.0
        self.brake = 0.0

        # Register variables
        self.register_variable(
            Real("velocity", causality=Fmi2Causality.input)
        )
        self.register_variable(
            Real("throttle", causality=Fmi2Causality.output)
        )
        self.register_variable(
            Real("brake", causality=Fmi2Causality.output)
        )

    def do_step(self, current_time: float, step_size: float) -> bool:
        """Execute control logic at each time step"""
        if self.velocity < 20.0:
            # Apply throttle when below threshold
            self.throttle = 1.0
            self.brake = 0.0
        else:
            # Apply brake when at or above threshold
            self.throttle = 0.0
            self.brake = 1.0
        print("running")
        return True
