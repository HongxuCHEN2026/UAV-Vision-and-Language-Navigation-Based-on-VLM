import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

WORLD = "agv"
BOOKSHELF_HOUSE = "house-bookshelf"
HOUSE_START = (17.0, 8.85)
HOUSE_RECORDING = Path(
    os.environ.get(
        "UAV_HOUSE_RECORDING", Path(__file__).with_name("upstream-house.json")
    )
)
PX4 = Path("/opt/px4")
MODELS = PX4 / "Tools/simulation/gz/models"


def world_name(scenario):
    return "house_bookshelf" if scenario == BOOKSHELF_HOUSE else WORLD


def replace_screen_with_bookshelf(geometry):
    (screen,) = (item for item in geometry if item["name"] == "workshop_search_screen")
    x, y, z = screen["center"]
    shelf = next((item for item in geometry if item["name"] == "workshop_shelf"))
    template_x, template_y, _ = shelf["center"]
    bookshelf = []
    for item in geometry:
        if not item["name"].startswith(("workshop_shelf", "workshop_book")):
            continue
        old_x, old_y, old_z = item["center"]
        half_x, half_y, half_z = item["half"]
        bookshelf.append(
            {
                **item,
                "name": item["name"].replace("workshop_", "doorway_bookshelf_", 1),
                "center": [x + old_y - template_y, y + old_x - template_x, old_z],
                "half": [half_y, half_x, half_z],
            }
        )
    backing = {
        **screen,
        "name": "doorway_bookshelf_back",
        "center": [x + shelf["half"][1] - 0.02, y, z],
        "half": [0.02, shelf["half"][0], screen["half"][2]],
        "color": shelf["color"],
    }
    index = geometry.index(screen)
    return geometry[:index] + [backing] + geometry[index + 1 :] + bookshelf


def box(name, pose, size, color, *, audit=True):
    topic = f"/agv/contact/{name}"
    sensor = (
        f'<sensor name="contact" type="contact"><always_on>true</always_on><contact><topic>{topic}</topic><collision>solid</collision></contact></sensor>'
        if audit
        else ""
    )
    return f'\n    <model name="{name}"><static>true</static><pose>{pose} 0 0 0</pose>\n      <link name="body">\n        <collision name="solid"><geometry><box><size>{size}</size></box></geometry></collision>\n        <visual name="surface"><geometry><box><size>{size}</size></box></geometry>\n          <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material>\n        </visual>{sensor}\n      </link>\n    </model>'


def write_world(scenario):
    if scenario not in ("house", BOOKSHELF_HOUSE):
        raise ValueError("Unsupported house scenario")
    geometry = json.loads(HOUSE_RECORDING.read_text(encoding="utf-8"))["world"][
        "geometry"
    ]
    if scenario == BOOKSHELF_HOUSE:
        geometry = replace_screen_with_bookshelf(geometry)
    models, topics = ([], [])
    for index, item in enumerate(geometry):
        if item.get("dynamic"):
            raise ValueError("The house baseline requires static geometry")
        name = f"{item['name']}_{index}"
        pose = " ".join(map(str, item["center"]))
        size = " ".join((str(2 * value) for value in item["half"]))
        color = " ".join(map(str, item["color"]))
        audit = item["name"] != "floor"
        models.append(box(name, pose, size, color, audit=audit))
        if audit:
            topics.append(f"/agv/contact/{name}")
    x, y = HOUSE_START
    spawn = f"{x} {y} .24 0 0 0"
    floor = ""
    drone = ET.parse(MODELS / "x500_base/model.sdf").getroot().find("model")
    drone.set("name", "agv_x500")
    drone.find("pose").text = spawn
    stock = ET.parse(MODELS / "x500/model.sdf").getroot()
    drone.extend(stock.findall("model/plugin"))
    camera = ET.fromstring(
        '\n      <sensor name="rgbd" type="rgbd_camera">\n        <pose>.22 0 .06 0 0 0</pose>\n        <topic>/agv/rgbd</topic><always_on>true</always_on><update_rate>8</update_rate>\n        <camera>\n          <horizontal_fov>1.25</horizontal_fov>\n          <image><width>160</width><height>120</height><format>R8G8B8</format></image>\n          <clip><near>.08</near><far>8</far></clip>\n        </camera>\n      </sensor>\n    '
    )
    resolution = os.environ.get("UAV_CAMERA_RESOLUTION", "160x120")
    if resolution not in ("160x120", "320x240"):
        raise ValueError("unsupported camera resolution")
    width, height = resolution.split("x")
    camera.find("camera/image/width").text = width
    camera.find("camera/image/height").text = height
    drone.find("link[@name='base_link']").append(camera)
    Path("world.sdf").write_text(
        f"""<?xml version="1.0"?>\n<sdf version="1.10"><world name="{world_name(scenario)}">\n  <physics name="default" type="ignored">\n    <max_step_size>0.004</max_step_size><real_time_factor>1</real_time_factor>\n  </physics>\n  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>\n  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">\n    <render_engine>ogre2</render_engine>\n  </plugin>\n  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>\n  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>\n  <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>\n  <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>\n  <plugin filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure"/>\n  <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer"/>\n  <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>\n  <spherical_coordinates>\n    <surface_model>EARTH_WGS84</surface_model>\n    <latitude_deg>47.397742</latitude_deg><longitude_deg>8.545594</longitude_deg>\n    <elevation>488</elevation><heading_deg>0</heading_deg>\n  </spherical_coordinates>\n  <scene><ambient>.7 .7 .7 1</ambient><shadows>false</shadows></scene>\n  <light name="sun" type="directional">\n    <pose>0 0 8 0 0 0</pose><diffuse>.9 .9 .9 1</diffuse><direction>-.2 .2 -1</direction>\n    <cast_shadows>false</cast_shadows>\n  </light>\n  {floor}\n  {''.join(models)}\n  {ET.tostring(drone, encoding='unicode')}\n</world></sdf>\n""",
        encoding="utf-8",
    )
    return topics
