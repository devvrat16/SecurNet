import os
import time
from mininet.net import Mininet
from mininet.node import RemoteController, OVSKernelSwitch
from mininet.cli import CLI
from mininet.log import setLogLevel, info
from mininet.link import TCLink

def create_topology():
    """
    Creates the network topology described in Section 4.4 of the Research Paper.
    - 2 Controllers (Ryu) - Implementation uses RemoteController to connect to running Ryu app
    - 6 Switches (switch_1 to switch_6)
    - 18 Hosts (3 hosts per switch)
    """
    net = Mininet(controller=RemoteController, link=TCLink, switch=OVSKernelSwitch)

    info( '*** Adding controller\n' )
    c0 = net.addController('c0', controller=RemoteController, ip='127.0.0.1', port=6633)

    secondary_controller = None
    if os.environ.get("ENABLE_SECONDARY_CONTROLLER", "0") == "1":
        secondary_controller = net.addController(
            'c1', controller=RemoteController, ip='127.0.0.1', port=6634
        )

    info( '*** Adding switches\n' )
    switches = []
    for i in range(1, 7):
        s = net.addSwitch(f's{i}', protocols='OpenFlow13')
        switches.append(s)

    info( '*** Adding hosts\n' )
    hosts = []
    host_count = 1
    # Paper Section 4.4: "Each switch accommodates three hosts"
    for sw in switches:
        for _ in range(3):
            h = net.addHost(f'h{host_count}', ip=f'10.0.0.{host_count}/24')
            net.addLink(h, sw)
            hosts.append(h)
            host_count += 1

    info( '*** Creating links between switches (Linear/Ring Topology implied or simple tree)\n' )
    # The paper description "interconnection of switches" is vague on the exact switch-to-switch topology.
    # Assuming a linear backbone or ring for redundancy common in such experiments.
    # Connecting s1-s2-s3-s4-s5-s6 for simplicity.
    for i in range(len(switches) - 1):
        net.addLink(switches[i], switches[i+1])

    info( '*** Starting network\n' )
    net.build()
    c0.start()
    if secondary_controller:
        secondary_controller.start()

    controller_list = [c0] if not secondary_controller else [c0, secondary_controller]
    for sw in switches:
    	sw.start(controller_list)
    	sw.cmd('ovs-vsctl set bridge {} protocols=OpenFlow13'.format(sw.name))
    time.sleep(5)
    info( '*** Network Started\n' )
    info( '*** Type "exit" to stop network\n' )
    
    # Paper Section 4.5: Performance Scenario
    # "The attacker gains control over one of the hosts... legitimate traffic comes from a different host"
    # User can run CLI commands here to simulate this.
    
    CLI(net)

    info( '*** Stopping network\n' )
    net.stop()

if __name__ == '__main__':
    setLogLevel('info')
    create_topology()

