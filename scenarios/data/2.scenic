#################################
# DESCRIPTION                   #
#################################

description = "Ego vehicle is following an adversary vehicle. Adversary suddenly stops and then resumes moving forward. Ego stops when safety distance is violated."

#################################
# MAP AND MODEL                 #
#################################

param map = localPath('../assets/Town05.xodr')
param carla_map = 'Town05'
model scenic.simulators.carla.model

#################################
# CONSTANTS                     #
#################################

MODEL = 'vehicle.mini.cooper_s_2021'

param EGO_SPEED = VerifaiRange(3, 5)
param EGO_BRAKE = VerifaiRange(0.5, 1.0)

ADV_INIT_DIST = VerifaiRange(22, 25)
param ADV_SPEED = VerifaiRange(3, 5)
param ADV_BRAKE = VerifaiRange(0.5, 1.0)

ADV_INIT_TIME = VerifaiRange(15,20)
ADV_STOP_TIME = VerifaiRange(10,15)

SAFE_DIST = 15
INIT_DIST = 80
TERM_DIST = 100

#################################
# AGENT BEHAVIORS               #
#################################

behavior BrakeBehavior(brake):
    take SetBrakeAction(brake)

behavior EgoBehavior():
    try:
        do FollowLaneBehavior(target_speed=globalParameters.EGO_SPEED)
    interrupt when withinDistanceToAnyObjs(self,SAFE_DIST):
        take SetBrakeAction(globalParameters.EGO_BRAKE)

behavior AdvBehavior():
    print("racheced init")
    do FollowLaneBehavior(target_speed=globalParameters.ADV_SPEED) for ADV_INIT_TIME seconds
    print("racheced to stop")
    do BrakeBehavior(globalParameters.ADV_BRAKE) for ADV_STOP_TIME seconds
    print("racheced resume")
    do FollowLaneBehavior(target_speed=globalParameters.ADV_SPEED) 

#################################
# SPATIAL RELATIONS             #
#################################

initLane = Uniform(*network.lanes)
egoSpawnPt = OrientedPoint in initLane.centerline

#################################
# SCENARIO SPECIFICATION        #
#################################

ego = Car at egoSpawnPt,
    with blueprint MODEL,
    with behavior EgoBehavior()

adv = Car following roadDirection from ego for ADV_INIT_DIST,
    with blueprint MODEL,
    with behavior AdvBehavior()

require (distance to intersection) > INIT_DIST
require (distance from adv to intersection) > INIT_DIST
terminate when (distance to egoSpawnPt) > TERM_DIST