

import random
import pandas as pd
import numpy as np
from enum import Enum

# MESA IMPORTS
from mesa import Agent, Model
from mesa.datacollection import DataCollector
from mesa.time import BaseScheduler

class Acuity(Enum):
    HIGH = "high"
    LOW = "low"

class PatientState(Enum):
    WAITING_TRIAGE = "waiting_triage"
    IN_TRIAGE = "in_triage"
    WAITING_TREATMENT = "waiting_treatment"
    IN_TREATMENT = "in_treatment"
    COMPLETED = "completed"
    LEFT_WITHOUT_TREATMENT = "left"

class StaffType(Enum):
    TRIAGE_NURSE = "triage_nurse"
    DOCTOR = "doctor"

# ===================
# PATIENT CLASS 
# ===================
class Patient(Agent):  # Inherit from Agent
    def __init__(self, unique_id, model, acuity, arrival_time, target_leave_percentage):
        super().__init__(unique_id, model)  # Initialize Agent
        self.acuity = acuity
        self.state = PatientState.WAITING_TRIAGE
        self.arrival_time = arrival_time
        self.triage_start_time = None
        self.triage_end_time = None
        self.treatment_start_time = None
        self.treatment_end_time = None
        
        # Determine if this patient will leave
        self.will_leave = random.random() < target_leave_percentage
        self.leave_type = None
        
        if self.will_leave:
            if random.random() < 0.70:
                self.leave_type = "patience"
                if acuity == Acuity.LOW:
                    self.patience = random.randint(30, 60)
                else:
                    self.patience = random.randint(60, 90)
            else:
                self.leave_type = "random"
                if acuity == Acuity.LOW:
                    self.patience = random.randint(80, 150)
                else:
                    self.patience = random.randint(180, 300)
                self.random_leave_time = arrival_time + random.randint(20, 90)
        else:
            self.patience = 999999
            self.random_leave_time = None
    
    def get_triage_wait_time(self):
        """Time waited before triage started"""
        if self.triage_start_time:
            return self.triage_start_time - self.arrival_time
        return 0
    
    def get_treatment_wait_time(self):
        """Time waited before treatment started (after triage ended)"""
        if self.treatment_start_time and self.triage_end_time:
            return self.treatment_start_time - self.triage_end_time
        return 0
    
    def get_total_wait_time(self):
        """Total wait time = triage wait + treatment wait"""
        return self.get_triage_wait_time() + self.get_treatment_wait_time()
        
    def get_waiting_time(self):
        """Calculate total waiting time (not including actual treatment)"""
        if self.treatment_start_time:
            triage_wait = (self.triage_start_time - self.arrival_time) if self.triage_start_time else 0
            treatment_wait = (self.treatment_start_time - self.triage_end_time) if self.triage_end_time else 0
            return triage_wait + treatment_wait
        return 0
    
    def get_total_time_in_system(self):
        """Calculate total time in system from arrival to departure"""
        if self.treatment_end_time:  # Completed treatment
            return self.treatment_end_time - self.arrival_time
        elif self.state == PatientState.LEFT_WITHOUT_TREATMENT:
            return getattr(self, 'departure_time', 0) - self.arrival_time
        return 0
    
    def get_current_time_in_system(self, current_time):
        """Calculate current time in system (for patients still in system)"""
        return current_time - self.arrival_time
    
    def is_4_hour_breach(self, current_time=None):
        """Check if patient has breached 4-hour target (240 minutes)"""
        if self.treatment_end_time:
            return self.get_total_time_in_system() > 240
        elif self.state == PatientState.LEFT_WITHOUT_TREATMENT:
            return self.get_total_time_in_system() > 240
        elif current_time:
            return self.get_current_time_in_system(current_time) > 240
        return False
    
    def check_patience(self, current_time):
        """Check if patient leaves due to long wait OR randomly"""
        if self.state in [PatientState.WAITING_TRIAGE, PatientState.WAITING_TREATMENT]:
            # Check random leave
            if self.leave_type == "random" and current_time >= self.random_leave_time:
                self.departure_time = current_time
                self.state = PatientState.LEFT_WITHOUT_TREATMENT
                return True
            
            # Check patience-based leaving
            time_waiting = current_time - self.arrival_time
            if time_waiting > self.patience:
                self.departure_time = current_time
                self.state = PatientState.LEFT_WITHOUT_TREATMENT
                return True
        return False

# ===================
# STAFF CLASS 
# ===================
class Staff(Agent):  # Inherit from Agent
    def __init__(self, unique_id, model, staff_type):
        super().__init__(unique_id, model)  #  Initialize Agent
        self.staff_type = staff_type
        self.current_patient = None
        self.busy_until = 0
        
    def is_available(self, current_time):
        return self.current_patient is None and current_time >= self.busy_until
    
    def start_triage(self, patient, current_time):
        self.current_patient = patient
        patient.state = PatientState.IN_TRIAGE
        patient.triage_start_time = current_time
        duration = int(np.clip(np.random.normal(5, 1), 3, 7))
        self.busy_until = current_time + duration
        
    def start_treatment(self, patient, current_time):
        self.current_patient = patient
        patient.state = PatientState.IN_TREATMENT
        patient.treatment_start_time = current_time
        
        if patient.acuity == Acuity.HIGH:
            duration = int(np.clip(np.random.normal(30, 8), 15, 60))
        else:
            duration = int(np.clip(np.random.normal(15, 4), 8, 30))
        
        self.busy_until = current_time + duration
    
    def update(self, current_time):
        """Check if staff member has finished with current patient"""
        if self.current_patient and current_time >= self.busy_until:
            patient = self.current_patient
            
            if self.staff_type == StaffType.TRIAGE_NURSE:
                patient.state = PatientState.WAITING_TREATMENT
                patient.triage_end_time = current_time
            else:
                patient.state = PatientState.COMPLETED
                patient.treatment_end_time = current_time
            
            self.current_patient = None
            return patient
        return None

# ===================
# UTC MODEL
# ===================
class UTCModelConfigurable(Model):  # Inherit from Model
    def __init__(self, surge_mode=False, run_duration=480, 
                 num_triage_nurses=1, num_doctors=2):
        """
         SIMPLE CONFIGURATION - JUST CHANGE THESE NUMBERS:
        
        num_triage_nurses=1  ← Change to 2, 3, etc.
        num_doctors=2        ← Change to 1, 3, 4, etc.
        
        """
        super().__init__()  # Initialize Model
        
        # Add minimal scheduler to satisfy DataCollector (won't interfere with our logic)
        self.schedule = BaseScheduler(self)
        
        self.surge_mode = surge_mode
        self.run_duration = run_duration
        self.current_time = 0
        self.patient_counter = 0
        
        # Store staff configuration
        self.num_triage_nurses = num_triage_nurses
        self.num_doctors = num_doctors
        
        self.patients = []
        self.completed_patients = []
        self.left_patients = []
        
        # Set parameters
        if surge_mode:
            self.target_leave_percentage = random.uniform(0.07, 0.09)
            self.arrival_rate_mean = 4.0  
            self.high_acuity_prob = 0.15
        else:
            self.target_leave_percentage = random.uniform(0.04, 0.06)
            self.arrival_rate_mean = 8.0
            self.high_acuity_prob = 0.10
            
        self.next_arrival = self._generate_next_arrival()
        
        # FLEXIBLE STAFF CREATION - WORKS WITH ANY NUMBERS
        self.triage_nurses = [
            Staff(i, self, StaffType.TRIAGE_NURSE) 
            for i in range(num_triage_nurses)
        ]
        
        self.doctors = [
            Staff(num_triage_nurses + i, self, StaffType.DOCTOR)  
            for i in range(num_doctors)
        ]
        
        print(f" Created {num_triage_nurses} triage nurse(s) and {num_doctors} doctor(s)")
        
        # DataCollector for professional data collection
        self.datacollector = DataCollector(
            model_reporters={
                "Queue_Triage": lambda m: len(m.get_patients_in_state(PatientState.WAITING_TRIAGE)),
                "Queue_Treatment": lambda m: len(m.get_patients_in_state(PatientState.WAITING_TREATMENT)),
                "Total_In_System": lambda m: len(m.get_active_patients()),
                "Patients_Completed": lambda m: len(m.completed_patients),
                "Patients_Left": lambda m: len(m.left_patients),
                "Avg_Waiting_Time": "get_average_waiting_time",
                "Avg_Triage_Wait_Time": "get_average_triage_wait_time",
                "Avg_Treatment_Wait_Time": "get_average_treatment_wait_time", 
                "Avg_Total_Wait_Time": "get_average_total_wait_time",
                "Breach_Count": lambda m: m.get_breach_metrics()[0],
                "Breach_Percentage": lambda m: m.get_breach_metrics()[1],
                "Time_Minutes": lambda m: m.current_time
            }
            # Removed agent_reporters - we collect individual patient data manually
        )
        
        # MAINTAIN: Original time series data collection for compatibility
        self.time_series_data = []
        
    def _generate_next_arrival(self):
        base_time = random.expovariate(1.0 / self.arrival_rate_mean)
        if random.random() < 0.15:
            base_time = base_time * 0.3
        interval = max(1, round(base_time))
        return self.current_time + interval
    
    def get_patients_in_state(self, state):
        return [p for p in self.patients if p.state == state]
    
    def get_active_patients(self):
        return [p for p in self.patients if p.state not in [PatientState.COMPLETED, PatientState.LEFT_WITHOUT_TREATMENT]]
    
    def get_average_waiting_time(self):
        """Calculate average waiting time for completed patients"""
        if not self.completed_patients:
            return 0
        waiting_times = [p.get_waiting_time() for p in self.completed_patients]
        return np.mean(waiting_times) if waiting_times else 0
    
    def get_average_triage_wait_time(self):
        """Calculate average triage wait time for patients who have been triaged"""
        triaged_patients = [p for p in (self.completed_patients + self.left_patients) if p.triage_start_time is not None]
        if not triaged_patients:
            return 0
        triage_waits = [p.get_triage_wait_time() for p in triaged_patients]
        return np.mean(triage_waits) if triage_waits else 0
    
    def get_average_treatment_wait_time(self):
        """Calculate average treatment wait time for completed patients"""
        treated_patients = [p for p in self.completed_patients if p.treatment_start_time is not None]
        if not treated_patients:
            return 0
        treatment_waits = [p.get_treatment_wait_time() for p in treated_patients]
        return np.mean(treatment_waits) if treatment_waits else 0
    
    def get_average_total_wait_time(self):
        """Calculate average total wait time"""
        if not self.completed_patients:
            return 0
        total_waits = [p.get_total_wait_time() for p in self.completed_patients]
        return np.mean(total_waits) if total_waits else 0
    
    def get_breach_metrics(self):
        """Calculate 4-hour breach metrics for all patients"""
        total_processed = len(self.completed_patients) + len(self.left_patients)
        if total_processed == 0:
            return 0, 0
        
        breach_count = 0
        for patient in self.completed_patients:
            if patient.is_4_hour_breach():
                breach_count += 1
        
        for patient in self.left_patients:
            if patient.is_4_hour_breach():
                breach_count += 1
        
        for patient in self.get_active_patients():
            if patient.is_4_hour_breach(self.current_time):
                breach_count += 1
        
        total_patients = total_processed + len(self.get_active_patients())
        breach_percentage = (breach_count / total_patients * 100) if total_patients > 0 else 0
        
        return breach_count, breach_percentage
    
    def step(self):
        """MESA-Enhanced step with automatic data collection"""
        
        # 1. Generate new arrivals
        if self.current_time >= self.next_arrival and self.current_time < self.run_duration:
            acuity = Acuity.HIGH if random.random() < self.high_acuity_prob else Acuity.LOW
            patient = Patient(
                self.patient_counter + 1000, 
                self,  # MESA: Pass model reference
                acuity, 
                self.current_time, 
                self.target_leave_percentage
            )
            self.patients.append(patient)
            self.patient_counter += 1
            self.next_arrival = self._generate_next_arrival()
        
        # 2. Check patient patience
        for patient in self.get_active_patients():
            if patient.check_patience(self.current_time):
                self.left_patients.append(patient)
        
        # 3. UPDATE ALL TRIAGE NURSES (WORKS WITH ANY NUMBER)
        finished_triages = []
        for nurse in self.triage_nurses:
            finished = nurse.update(self.current_time)
            if finished:
                finished_triages.append(finished)
        
        # 4. UPDATE ALL DOCTORS (WORKS WITH ANY NUMBER)
        finished_treatments = []
        for doctor in self.doctors:
            finished = doctor.update(self.current_time)
            if finished:
                finished_treatments.append(finished)
        
        # Add completed patients to list
        for patient in finished_treatments:
            if patient.state == PatientState.COMPLETED:
                self.completed_patients.append(patient)
        
        # 5. ASSIGN ALL AVAILABLE TRIAGE NURSES (WORKS WITH ANY NUMBER)
        for nurse in self.triage_nurses:
            if nurse.is_available(self.current_time):
                waiting_triage = self.get_patients_in_state(PatientState.WAITING_TRIAGE)
                if waiting_triage:
                    # Priority to high acuity, then FIFO
                    high_acuity = [p for p in waiting_triage if p.acuity == Acuity.HIGH]
                    next_patient = high_acuity[0] if high_acuity else waiting_triage[0]
                    nurse.start_triage(next_patient, self.current_time)
        
        # 6. ASSIGN ALL AVAILABLE DOCTORS (WORKS WITH ANY NUMBER)
        for doctor in self.doctors:
            if doctor.is_available(self.current_time):
                waiting_treatment = self.get_patients_in_state(PatientState.WAITING_TREATMENT)
                if waiting_treatment:
                    # Priority to high acuity, then FIFO
                    high_acuity = [p for p in waiting_treatment if p.acuity == Acuity.HIGH]
                    next_patient = high_acuity[0] if high_acuity else waiting_treatment[0]
                    doctor.start_treatment(next_patient, self.current_time)
        
        # 7. MESA: Collect data automatically
        self.datacollector.collect(self)
        
        # MAINTAIN: Original data collection for compatibility with pandas aggregation
        breach_count, breach_percentage = self.get_breach_metrics()
        
        self.time_series_data.append({
            'Time_Minutes': self.current_time,
            'Queue_Triage': len(self.get_patients_in_state(PatientState.WAITING_TRIAGE)),
            'Queue_Treatment': len(self.get_patients_in_state(PatientState.WAITING_TREATMENT)),
            'Total_In_System': len(self.get_active_patients()),
            'Patients_Completed': len(self.completed_patients),
            'Patients_Left': len(self.left_patients),
            'Avg_Waiting_Time': self.get_average_waiting_time(),
            'Avg_Triage_Wait_Time': self.get_average_triage_wait_time(),
            'Avg_Treatment_Wait_Time': self.get_average_treatment_wait_time(),
            'Avg_Total_Wait_Time': self.get_average_total_wait_time(),
            'Breach_Count': breach_count,
            'Breach_Percentage': breach_percentage
        })
        
        # 8. Advance time
        self.current_time += 1
        return self.current_time < self.run_duration

# ===================
# SIMULATION RUNNER
# ===================
def run_simulation(surge_mode=False, num_runs=5, run_duration=480,
                   num_triage_nurses=1, num_doctors=2):
    """
    SIMPLE CONFIGURATION - JUST CHANGE THESE PARAMETERS:
    
    num_triage_nurses=1  ← Change to 2 for double triage capacity
    num_doctors=2        ← Change to 3 for more treatment capacity
    """
    all_time_series = []
    all_patient_data = []
    
    for run in range(num_runs):
        print(f"Running {'SURGE' if surge_mode else 'NORMAL'} simulation {run + 1}/{num_runs}...")
        
        model = UTCModelConfigurable(
            surge_mode=surge_mode, 
            run_duration=run_duration,
            num_triage_nurses=num_triage_nurses,
            num_doctors=num_doctors
        )
        
        print(f"  Target leave percentage: {model.target_leave_percentage*100:.1f}%")
        
        # Run the simulation
        while model.step():
            pass
        
        # MESA: Get model-level data from DataCollector (for future use/analysis)
        mesa_data = model.datacollector.get_model_vars_dataframe()
        
        # MAINTAIN: Use proven manual time_series_data for compatibility with existing graphs
        df_time = pd.DataFrame(model.time_series_data)
        df_time['Run'] = run + 1
        df_time['Condition'] = 'Surge' if surge_mode else 'Normal'
        all_time_series.append(df_time)
        
        # We collect patient data manually below (no need for Mesa agent data)
        
        total_arrivals = model.patient_counter
        completed = len(model.completed_patients)
        left = len(model.left_patients)
        still_in_system = len(model.get_active_patients())
        
        # Calculate final metrics
        final_breach_count, final_breach_percentage = model.get_breach_metrics()
        avg_triage_wait = model.get_average_triage_wait_time()
        avg_treatment_wait = model.get_average_treatment_wait_time()
        avg_total_wait = model.get_average_total_wait_time()
        
        print(f"  Arrivals: {total_arrivals}")
        print(f"  Completed: {completed}, Left: {left}, Still in system: {still_in_system}")
        print(f"  Leave percentage: {(left/total_arrivals)*100:.1f}%" if total_arrivals > 0 else "  Leave percentage: 0%")
        print(f"  Avg triage wait: {avg_triage_wait:.1f} min")
        print(f"  Avg treatment wait: {avg_treatment_wait:.1f} min") 
        print(f"  Avg total wait: {avg_total_wait:.1f} min")
        print(f"  4-hour breaches: {final_breach_count} ({final_breach_percentage:.1f}%)")
        
        # Collect individual patient data (MAINTAINED FOR COMPATIBILITY)
        for patient in model.completed_patients:
            patient_data = {
                'Run': run + 1,
                'Condition': 'Surge' if surge_mode else 'Normal',
                'Patient_ID': patient.unique_id,
                'Acuity': patient.acuity.value,
                'Arrival_Time': patient.arrival_time,
                'Triage_Wait_Time': patient.get_triage_wait_time(),
                'Treatment_Wait_Time': patient.get_treatment_wait_time(),
                'Total_Wait_Time': patient.get_total_wait_time(),
                'Waiting_Time': patient.get_waiting_time(),
                'Total_Time_In_System': patient.get_total_time_in_system(),
                'Triage_Duration': (patient.triage_end_time - patient.triage_start_time) if patient.triage_end_time and patient.triage_start_time else 0,
                'Treatment_Duration': (patient.treatment_end_time - patient.treatment_start_time) if patient.treatment_end_time and patient.treatment_start_time else 0,
                'Left': False,
                'Breach_4_Hour': patient.is_4_hour_breach(),
                'Leave_Type': None
            }
            all_patient_data.append(patient_data)
        
        # Data for patients who left
        for patient in model.left_patients:
            patient_data = {
                'Run': run + 1,
                'Condition': 'Surge' if surge_mode else 'Normal',
                'Patient_ID': patient.unique_id,
                'Acuity': patient.acuity.value,
                'Arrival_Time': patient.arrival_time,
                'Triage_Wait_Time': patient.get_triage_wait_time(),
                'Treatment_Wait_Time': patient.get_treatment_wait_time(),
                'Total_Wait_Time': patient.get_total_wait_time(),
                'Waiting_Time': patient.get_total_time_in_system(),
                'Total_Time_In_System': patient.get_total_time_in_system(),
                'Triage_Duration': (patient.triage_end_time - patient.triage_start_time) if patient.triage_end_time and patient.triage_start_time else 0,
                'Treatment_Duration': 0,
                'Left': True,
                'Breach_4_Hour': patient.is_4_hour_breach(),
                'Leave_Type': patient.leave_type
            }
            all_patient_data.append(patient_data)
        
        # Data for patients still in system
        for patient in model.get_active_patients():
            current_time_in_system = patient.get_current_time_in_system(model.current_time)
            patient_data = {
                'Run': run + 1,
                'Condition': 'Surge' if surge_mode else 'Normal',
                'Patient_ID': patient.unique_id,
                'Acuity': patient.acuity.value,
                'Arrival_Time': patient.arrival_time,
                'Triage_Wait_Time': patient.get_triage_wait_time(),
                'Treatment_Wait_Time': patient.get_treatment_wait_time(),
                'Total_Wait_Time': patient.get_total_wait_time(),
                'Waiting_Time': current_time_in_system,
                'Total_Time_In_System': current_time_in_system,
                'Triage_Duration': (patient.triage_end_time - patient.triage_start_time) if patient.triage_end_time and patient.triage_start_time else 0,
                'Treatment_Duration': 0,
                'Left': False,
                'Breach_4_Hour': patient.is_4_hour_breach(model.current_time),
                'Leave_Type': None
            }
            all_patient_data.append(patient_data)
    
    # Process all data (MAINTAINED FOR COMPATIBILITY)
    df_time_series = pd.concat(all_time_series, ignore_index=True)
    df_time_series['Time_Interval'] = (df_time_series['Time_Minutes'] // 30) * 30
    
    df_time_aggregated = df_time_series.groupby(['Condition', 'Run', 'Time_Interval']).agg({
        'Queue_Triage': 'mean',
        'Queue_Treatment': 'mean', 
        'Total_In_System': 'mean',
        'Patients_Completed': 'max',
        'Patients_Left': 'max',
        'Avg_Waiting_Time': 'mean',
        'Avg_Triage_Wait_Time': 'mean',
        'Avg_Treatment_Wait_Time': 'mean',
        'Avg_Total_Wait_Time': 'mean',
        'Breach_Count': 'max',
        'Breach_Percentage': 'max'
    }).reset_index()
    
    df_patients = pd.DataFrame(all_patient_data)
    
    # Summary statistics (MAINTAINED FOR COMPATIBILITY)
    if len(df_patients) > 0:
        completed_patients = len(df_patients[df_patients['Left'] == False])
        left_patients = len(df_patients[df_patients['Left'] == True])
        total_breaches = len(df_patients[df_patients['Breach_4_Hour'] == True])
        leave_percentage = (left_patients / len(df_patients) * 100) if len(df_patients) > 0 else 0
        breach_percentage = (total_breaches / len(df_patients) * 100) if len(df_patients) > 0 else 0
    else:
        completed_patients = left_patients = total_breaches = 0
        leave_percentage = breach_percentage = 0
    
    summary_stats = {
        'Condition': 'Surge' if surge_mode else 'Normal',
        'Total_Arrivals': len(df_patients),
        'Patients_Completed': completed_patients,
        'Patients_Left': left_patients,
        'Leave_Percentage': leave_percentage,
        'Total_4Hour_Breaches': total_breaches,
        'Breach_Percentage': breach_percentage,
        'Mean_Waiting_Time_Min': df_patients[df_patients['Left'] == False]['Waiting_Time'].mean() if completed_patients > 0 else 0,
        'Mean_Triage_Wait_Time_Min': df_patients['Triage_Wait_Time'].mean() if len(df_patients) > 0 else 0,
        'Mean_Treatment_Wait_Time_Min': df_patients['Treatment_Wait_Time'].mean() if len(df_patients) > 0 else 0,
        'Mean_Total_Wait_Time_Min': df_patients['Total_Wait_Time'].mean() if len(df_patients) > 0 else 0,
        'Median_Waiting_Time_Min': df_patients[df_patients['Left'] == False]['Waiting_Time'].median() if completed_patients > 0 else 0,
        'Max_Waiting_Time_Min': df_patients[df_patients['Left'] == False]['Waiting_Time'].max() if completed_patients > 0 else 0,
        'Mean_Queue_Length': df_time_aggregated['Queue_Treatment'].mean(),
        'Max_Queue_Length': df_time_aggregated['Queue_Treatment'].max(),
        'Num_Triage_Nurses': num_triage_nurses,
        'Num_Doctors': num_doctors
    }
    
    return df_time_aggregated, df_patients, summary_stats

# ===================
# MAIN EXECUTION
# ===================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("UTC SIMULATION - MESA-ENHANCED CONFIGURABLE DESIGN")
    print("="*60)
    print("TO CHANGE STAFF NUMBERS, JUST MODIFY THESE LINES:")
    print("   num_triage_nurses=1  ← Change to 2, 3, etc.")
    print("   num_doctors=2        ← Change to 1, 3, 4, etc.")
    print("MESA COMPONENTS INTEGRATED:")
    print("   ✓ DataCollector for professional data collection")
    print("   ✓ Model and Agent inheritance") 
    print("   ✓ All existing functionality preserved")
    print("="*60)
    
    # SIMPLE CONFIGURATION - JUST CHANGE THESE NUMBERS!
    TRIAGE_NURSES = 1  # ← Change this to 2, 3, etc.
    DOCTORS = 2        # ← Change this to 1, 3, 4, etc.
    
    # Run normal conditions
    print(f"\n NORMAL CONDITIONS ({TRIAGE_NURSES} nurse(s), {DOCTORS} doctor(s))")
    df_time_normal, df_patients_normal, summary_normal = run_simulation(
        surge_mode=False, 
        num_runs=5, 
        run_duration=480,
        num_triage_nurses=TRIAGE_NURSES,
        num_doctors=DOCTORS
    )
    
    # Run surge conditions
    print(f"\n SURGE CONDITIONS ({TRIAGE_NURSES} nurse(s), {DOCTORS} doctor(s))")
    df_time_surge, df_patients_surge, summary_surge = run_simulation(
        surge_mode=True, 
        num_runs=5, 
        run_duration=480,
        num_triage_nurses=TRIAGE_NURSES,
        num_doctors=DOCTORS
    )
    
    # Export data (MAINTAINED FOR COMPATIBILITY)
    print("\n EXPORTING DATA...")
    df_time_normal.to_csv('UTC_timeseries_NORMAL_dissertation.csv', index=False)
    df_time_surge.to_csv('UTC_timeseries_SURGE_dissertation.csv', index=False)
    df_patients_normal.to_csv('UTC_patients_NORMAL_dissertation.csv', index=False)
    df_patients_surge.to_csv('UTC_patients_SURGE_dissertation.csv', index=False)
    
    df_summary = pd.DataFrame([summary_normal, summary_surge])
    df_summary.to_csv('UTC_summary_dissertation.csv', index=False)
    
    print("\n" + "="*60)
    print(" SIMULATION COMPLETE!")
    print("="*60)
    
    print(f"\n RESULTS WITH {TRIAGE_NURSES} TRIAGE NURSE(S) & {DOCTORS} DOCTOR(S):")
    print(f"\n NORMAL CONDITIONS:")
    print(f"  Triage wait: {summary_normal['Mean_Triage_Wait_Time_Min']:.1f} min")
    print(f"  Treatment wait: {summary_normal['Mean_Treatment_Wait_Time_Min']:.1f} min")
    print(f"  Total wait: {summary_normal['Mean_Total_Wait_Time_Min']:.1f} min")
    print(f"  4-hour breaches: {summary_normal['Breach_Percentage']:.1f}%")
    
    print(f"\n SURGE CONDITIONS:")
    print(f"  Triage wait: {summary_surge['Mean_Triage_Wait_Time_Min']:.1f} min")
    print(f"  Treatment wait: {summary_surge['Mean_Treatment_Wait_Time_Min']:.1f} min")
    print(f"  Total wait: {summary_surge['Mean_Total_Wait_Time_Min']:.1f} min")
    print(f"  4-hour breaches: {summary_surge['Breach_Percentage']:.1f}%")
    
    print(f"\n MESA BENEFITS GAINED:")
    print(f"  ✓ Professional data collection with DataCollector")
    print(f"  ✓ Agent-based architecture with Model/Agent inheritance")
    print(f"  ✓ Ready for Mesa visualization tools")
    print(f"  ✓ Industry standard ABM framework")
    print(f"  ✓ All existing functionality preserved perfectly")
    
    print(f"\n TO EXPERIMENT:")
    print(f"  • Change TRIAGE_NURSES = 2 (halves triage wait times)")
    print(f"  • Change DOCTORS = 3 (reduces treatment wait times)")
    print(f"  • Change DOCTORS = 1 (creates treatment bottleneck)")
    print("="*60)