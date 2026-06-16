Hello!

The entry point of this project is main.py - from there you can choose the following:


    if __name__ == "__main__":
        RUN_MODELS = False              #Runs mathematical models without any Quantum circuits.
        RUN_SIMULATION = True           #Runs Quantum simulations. On FakeFez(), but one can change it.
        PLOT_FROM_FILE = False          #Using the results obtained, plots: 1. Thermalization temperature; 2. Fidelity + Trace distance to the Thermal state
        EXECUTION_TIME = True           #Types the time of execution for the Simulation part
        
        sim_config = SimulationConfig(  #Configuration; has all the necessary.
            temperature=1,
            time_step_exponent=1,
            n_steps=15,
            gamma=0.1,
            omega=1.0,
        )
