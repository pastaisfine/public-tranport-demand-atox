# Product Requirements Document (PRD)
## AI-Powered Public Transport Demand Management and Passenger Redistribution System

**Project:** Public Transport Hackathon  
**Geographical Scope:** Kuala Lumpur and Klang Valley, Malaysia  
**Transport Modes:** LRT, MRT, BRT and Rapid KL Bus  
**Prediction Interval:** 15 minutes  
**Document Status:** Proposed baseline for team agreement  
**Version:** 1.0

---

# 1. Product Overview

## 1.1 Problem Statement

Public transport networks experience temporary demand surges during major events such as concerts, festivals, sporting events and public gatherings.

These surges can result in:
- Station overcrowding.
- Excessive passenger waiting times.
- Uneven distribution of passengers across nearby stations.
- Underutilization of alternative transport routes.
- Difficulty coordinating passenger movement during peak periods.

Existing transport infrastructure has finite capacity. Expanding infrastructure to accommodate temporary demand surges is expensive and inefficient.

The proposed solution introduces an AI-powered demand management system that predicts passenger demand, identifies congestion risks and redistributes passengers across alternative transport routes.

## 1.2 Proposed Solution

Develop an intelligent public transport management platform that integrates:

1. Data engineering for acquiring, processing and integrating Malaysian transport datasets.
2. Machine learning for forecasting passenger demand at 15-minute intervals.
3. Mathematical optimization for distributing passengers across alternative routes.
4. AI-powered route recommendation for explaining and communicating alternative travel options.
5. An operational dashboard for security personnel and transport operators to monitor congestion and coordinate passenger redistribution.

The objective is to improve passenger distribution, reduce congestion and utilize existing public transport infrastructure more efficiently.

# 2. Project Objectives

The system must:

1. Predict passenger demand across selected public transport stations.
2. Identify stations experiencing or approaching capacity constraints.
3. Identify alternative stations and transport routes.
4. Recommend passenger redistribution strategies.
5. Generate understandable route recommendations for operational personnel.
6. Allow security personnel to review and approve passenger diversion recommendations.
7. Demonstrate how existing transport infrastructure can handle temporary demand surges through intelligent passenger distribution.

# 3. Project Scope

## 3.1 Geographical Coverage

The prototype focuses exclusively on Kuala Lumpur and Klang Valley.

## 3.2 Supported Transport Networks

| Transport mode | Included network |
|---|---|
| LRT | Ampang / Sri Petaling Line |
| LRT | Kelana Jaya Line |
| MRT | Kajang Line |
| MRT | Putrajaya Line |
| BRT | Sunway BRT Line |
| Bus | Rapid KL Bus |

## 3.3 Target Users

**Primary users:**
- Transport operations personnel.
- Station security personnel.
- Event crowd management personnel.

**Secondary users:**
- Public transport passengers.
- Event organizers.
- Transport network administrators.

# 4. System Architecture

The system consists of five major components.

## 4.1 Data Engineering Layer

**Objective:** Establish a unified transportation dataset combining actual Malaysian transport data and synthetic data.

Responsibilities:

- Extract public transportation datasets.
- Integrate station and route information.
- Process historical passenger ridership.
- Generate synthetic demand at 15-minute intervals.
- Generate synthetic event-driven demand.
- Integrate weather and calendar information.
- Store processed datasets in a centralized database.

### Data sources

| Dataset | Source | Usage |
|---|---|---|
| Daily ridership | data.gov.my | Historical demand baseline |
| Rapid Rail OD | data.gov.my | Station-to-station passenger flows |
| BRT OD | data.gov.my | BRT passenger flows |
| GTFS Static | data.gov.my | Stations, routes and schedules |
| Weather | MET Malaysia | Weather features |
| Public holidays | Government calendar | Holiday indicators |
| Event information | Synthetic generator | Event-driven demand |

### Synthetic data requirements

The system must generate missing granular information, including:

- 15-minute passenger demand.
- Hourly passenger demand.
- Event-related passenger surges.
- Station-level passenger arrivals.
- Origin–destination passenger flows where actual granular data is unavailable.
- Estimated station occupancy.
- Estimated passenger queues.

All synthetic records must be identifiable through a data provenance field.

Synthetic observations must not be represented as actual historical measurements.

## 4.2 Machine Learning Layer

**Objective:** Forecast passenger demand at 15-minute intervals.

### Input features

| Feature | Description |
|---|---|
| Timestamp | Observation timestamp |
| Hour | Hour of the day |
| Day of week | Monday to Sunday |
| Weekend | Weekend indicator |
| Public holiday | Holiday indicator |
| Event indicator | Whether a major event is occurring |
| Event type | Concert, festival, sports event, etc. |
| Transport mode | LRT, MRT, BRT or bus |
| Origin station | Starting station |
| Destination station | Ending station |
| Historical demand | Previous passenger demand |
| Weather | Weather condition |
| Temperature | Recorded or simulated temperature |
| Rainfall | Rainfall measurement |

### Prediction requirements

The model must:

1. Forecast passenger demand for each 15-minute interval.
2. Support station-level demand prediction.
3. Support OD-level demand prediction where sufficient data exists.
4. Incorporate historical demand patterns.
5. Account for calendar and event-related features.
6. Produce predicted passenger counts.
7. Provide prediction timestamps and relevant station identifiers.

### Model evaluation

The team should evaluate forecasting performance using:

- MAE (Mean Absolute Error).
- RMSE (Root Mean Squared Error).
- WAPE (Weighted Absolute Percentage Error).

The model must be evaluated against a simple baseline model.

Synthetic training data must be clearly distinguished from actual historical validation data. Where actual granular ground truth is unavailable, evaluation results must be described as simulation-based rather than real-world predictive accuracy.

## 4.3 Mathematical Optimization Layer

**Objective:** Redistribute passenger demand across alternative routes while respecting operational constraints.

### Functional requirements

The optimization engine must:

1. Receive predicted passenger demand.
2. Receive available station and route capacity estimates.
3. Identify overloaded or potentially congested stations.
4. Identify alternative stations within the permitted walking distance.
5. Calculate alternative transport routes.
6. Allocate passengers across available alternatives.
7. Minimize congestion and excessive passenger travel time.

### Optimization constraints

- Maximum station capacity.
- Maximum estimated route capacity.
- Maximum permitted walking distance.
- Route availability.
- Transport operating hours.
- Passenger allocation requirements.
- Safety and operational restrictions.

### Optimization output

The engine must produce:

- Recommended alternative routes.
- Passenger allocation per route.
- Expected congestion reduction.
- Estimated waiting time.
- Estimated walking distance.
- Capacity utilization.
- Reason for each recommendation.

The optimization engine must prioritize feasible routes rather than simply selecting the geographically nearest station.

## 4.4 AI Recommendation Layer

**Objective:** Interpret optimization results and provide understandable route recommendations.

The AI component acts as an operational recommendation assistant.

### Functional requirements

The AI must:

1. Receive route alternatives generated by the routing engine.
2. Receive congestion estimates and capacity information.
3. Explain why a particular alternative route is recommended.
4. Recommend alternative stations.
5. Generate understandable instructions for operational personnel.
6. Answer questions about available routes and congestion.
7. Explain the expected impact of passenger redistribution.

### Example interaction

**Operations personnel:**

"Station A is experiencing severe congestion. What alternatives are available?"

**AI assistant:**

"Station A is approaching its estimated passenger capacity. Station B is approximately 1 km away and has sufficient estimated capacity. Redirecting a portion of passengers to Station B is recommended to reduce congestion at Station A."

### AI constraints

- The AI must not invent transport stations or routes.
- The AI must not assume unavailable capacity.
- Recommendations must be grounded in outputs from the routing and optimization engines.
- The AI must respect operational restrictions.
- Recommendations must be reviewed by authorized personnel before implementation.

## 4.5 Operational Dashboard

**Objective:** Provide a centralized interface for monitoring demand and coordinating passenger movement.

### Dashboard requirements

**A. Network overview**
- Map of supported public transport stations.
- Transport network visualization.
- Current or simulated passenger demand.
- Station congestion indicators.

**B. Demand monitoring**
- Predicted passenger demand.
- Demand trends over time.
- Passenger distribution across stations.
- 15-minute demand forecasting.

**C. Congestion monitoring**
- Station capacity utilization.
- Congestion warnings.
- Estimated queue lengths.
- Overloaded station identification.

**D. Alternative route recommendations**
- Recommended alternative stations.
- Walking distance.
- Available transport connections.
- Expected congestion reduction.
- Suggested passenger allocation.

**E. Operational controls**
- Approve recommendations.
- Reject recommendations.
- Initiate simulated passenger diversion.
- Monitor allocation outcomes.

# 5. Primary Demonstration Scenario

## 5.1 Scenario: Post-Concert Passenger Redistribution

A major concert concludes in Kuala Lumpur, resulting in a sudden increase in public transport demand.

Thousands of passengers attempt to leave the venue simultaneously.

The nearest LRT station experiences excessive passenger demand.

Two possible routes are available:

**Route A: Nearest station**
- Shortest walking distance.
- Extremely high passenger demand.
- Long estimated waiting time.
- Approaching station capacity.

**Route B: Alternative station**
- Approximately 1 km walking distance.
- Lower passenger demand.
- Available transport capacity.
- Shorter estimated waiting time.

## 5.2 System Workflow

1. The data pipeline retrieves historical transportation information and generates the concert scenario.
2. The ML model predicts passenger demand for the upcoming 15-minute intervals.
3. The congestion monitoring engine identifies Route A as approaching capacity.
4. The optimization engine calculates feasible alternative passenger allocations.
5. The AI assistant explains why Route B is recommended.
6. Security personnel review the recommendation.
7. Personnel approve the simulated passenger diversion.
8. The dashboard displays the updated passenger distribution.
9. The system demonstrates the reduction in estimated congestion.

## 5.3 Expected Demonstration Outcome

The system should demonstrate that passenger demand can be redistributed across multiple transport stations rather than concentrating everyone at the nearest station.

The key performance indicators are:

- Reduction in estimated station congestion.
- Reduction in estimated passenger waiting time.
- Improved capacity utilization.
- Passenger distribution across alternative routes.
- Feasibility of the recommended routes.

# 6. Data Requirements and Database Design

The database should contain the following logical entities.

| Table | Purpose |
|---|---|
| stations | Station identifiers, names and coordinates |
| routes | Transport connections and route information |
| schedules | Transport operating schedules |
| demand_observations | Historical and synthetic passenger demand |
| od_flows | Passenger flows between origin and destination |
| events | Event information and event-related demand |
| weather | Weather observations and forecasts |
| station_capacity | Estimated station capacity |
| route_capacity | Estimated route capacity |
| predictions | ML-generated demand forecasts |
| recommendations | AI and optimization recommendations |
| allocations | Passenger distribution decisions |
| operations_log | Approval and operational activity |

### Data integrity requirements

- Every station must have a unique identifier.
- Every route must reference valid stations.
- Every demand record must have a timestamp.
- Actual and synthetic observations must be distinguishable.
- All timestamps must use a consistent timezone.
- Passenger counts must be non-negative integers.
- Daily demand reconciliation must be performed where synthetic intervals are derived from daily totals.

# 7. Functional Requirements Summary

| ID | Requirement | Priority |
|---|---|---|
| FR-01 | Extract Malaysian transportation datasets | Must have |
| FR-02 | Integrate transportation network data | Must have |
| FR-03 | Generate synthetic 15-minute demand | Must have |
| FR-04 | Generate event-driven passenger demand | Must have |
| FR-05 | Store integrated datasets | Must have |
| FR-06 | Forecast passenger demand | Must have |
| FR-07 | Detect potential congestion | Must have |
| FR-08 | Identify alternative stations | Must have |
| FR-09 | Calculate feasible transport routes | Must have |
| FR-10 | Optimize passenger allocation | Must have |
| FR-11 | Generate AI route recommendations | Must have |
| FR-12 | Display demand and congestion dashboard | Must have |
| FR-13 | Allow personnel to approve diversions | Must have |
| FR-14 | Display simulated redistribution outcomes | Must have |
| FR-15 | Track recommendation and approval history | Should have |

# 8. Non-Functional Requirements

**Performance**
- Demand forecasting should support 15-minute prediction intervals.
- Route recommendations should be generated within an acceptable operational response time.
- The system should support multiple stations and alternative routes.

**Scalability**
- Data ingestion should support additional transportation networks.
- The architecture should allow additional stations and transport modes.
- Prediction and optimization services should be independently maintainable.

**Reliability**
- Missing or invalid data must be handled.
- Failed predictions must not automatically trigger passenger diversions.
- Recommendations must include their underlying assumptions.

**Explainability**
- The system must explain congestion warnings.
- Recommendations must include the reasoning behind route selection.
- Synthetic data must be clearly identified.

**Safety**
- The system must not automatically redirect real passengers.
- Human approval is required for operational recommendations.
- Only verified and operationally available routes may be recommended.

# 9. Proposed Technical Architecture

The following is a proposed technology stack, subject to team agreement.

| Component | Proposed technology |
|---|---|
| Data ingestion | Python |
| Data processing | Pandas / Polars |
| Data storage | PostgreSQL |
| Geospatial processing | PostGIS |
| Data scheduling | Apache Airflow or Python scheduler |
| ML forecasting | Scikit-learn / XGBoost |
| Route calculation | NetworkX / OSRM |
| Mathematical optimization | Google OR-Tools |
| AI assistant | LLM API with structured tool calling |
| Backend | FastAPI |
| Frontend | React / Next.js |
| Map visualization | Mapbox / Leaflet |

The stack is not mandatory. The team may replace components depending on implementation time and available infrastructure.

# 10. Success Metrics

The prototype will be evaluated using the following metrics.

| Category | Measurement |
|---|---|
| Data engineering | Successful integration of actual and synthetic data |
| Data integrity | Daily demand reconciliation |
| ML | Forecasting error against a defined baseline |
| Optimization | Reduction in simulated congestion |
| Routing | Feasible alternative routes |
| AI | Accuracy and relevance of recommendations |
| Dashboard | Successful visualization of demand and allocations |
| Operations | Successful approval and execution of simulated diversions |

The team should avoid claiming actual operational improvements based exclusively on synthetic simulation results.

# 11. Project Limitations and Assumptions

1. Publicly available datasets may not provide 15-minute station-level passenger counts.
2. Synthetic data will be used to fill missing temporal and operational dimensions.
3. Passenger capacity estimates may require assumptions where operator data is unavailable.
4. Daily OD flows cannot independently establish exact passenger arrival times.
5. Real-time station occupancy and queue measurements may not be accessible.
6. The prototype will simulate passenger redistribution rather than control actual transport infrastructure.
7. AI-generated recommendations depend on the accuracy of the underlying network, demand and capacity data.

# 12. Project Deliverables

The team must deliver:

1. An integrated Malaysian transportation dataset.
2. A synthetic data generation pipeline.
3. A centralized database.
4. A trained passenger demand forecasting model.
5. A congestion detection mechanism.
6. A route calculation and optimization engine.
7. An AI-powered recommendation assistant.
8. An operational dashboard.
9. A working post-concert passenger redistribution demonstration.

# 13. Definition of Done

The project is considered complete when:

- Actual transportation data can be successfully ingested.
- Synthetic passenger demand can be generated at 15-minute intervals.
- The dataset is accessible through the backend.
- The ML model produces demand forecasts.
- The system identifies an overloaded station.
- The optimization engine identifies feasible alternative routes.
- The AI explains the recommended alternatives.
- Security personnel can approve a simulated diversion.
- The dashboard displays the resulting passenger distribution.
- The demonstration successfully illustrates reduced congestion under the simulated scenario.

---

**End of PRD — Version 1.0**
