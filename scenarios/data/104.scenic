#################################
# DESCRIPTION                   #
#################################

description = "Ego vehicle is travelling at the constant speed in a column of adversary vehicle."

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

param EGO_SPEED = VerifaiRange(2, 5) #ADV2 nad ADV3 will have the same speed

param ADV1_DIST = VerifaiRange(-15, -20)
param ADV2_DIST = VerifaiRange(15, 20)
param ADV3_DIST = globalParameters.ADV2_DIST + VerifaiRange(20, 25)

INIT_DIST = 50
TERM_DIST = 100

#################################
# AGENT BEHAVIORS               #
#################################

behavior EgoBehavior():
	do FollowLaneBehavior(target_speed=globalParameters.EGO_SPEED) 

#################################
# SPATIAL RELATIONS             #
#################################

initLane = Uniform(*network.lanes)
egoSpawnPt = OrientedPoint in initLane.centerline
egoLaneSecToSwitch = initLane.sectionAt(egoSpawnPt).laneToRight

#################################
# SCENARIO SPECIFICATION        #
#################################

ego = Car at egoSpawnPt,
	with blueprint MODEL,
	with behavior EgoBehavior()

adversary_1 = Car following roadDirection for globalParameters.ADV1_DIST,
	with blueprint MODEL,
	with behavior EgoBehavior()

adversary_2 = Car following roadDirection for globalParameters.ADV2_DIST,
	with blueprint MODEL,
	with behavior EgoBehavior()

adversary_3 = Car following roadDirection for globalParameters.ADV3_DIST,
	with blueprint MODEL,
	with behavior EgoBehavior()

require (distance to intersection) > INIT_DIST
require (distance from adversary_1 to intersection) > INIT_DIST
require (distance from adversary_2 to intersection) > INIT_DIST
require (distance from adversary_3 to intersection) > INIT_DIST
terminate when (distance to egoSpawnPt) > TERM_DIST