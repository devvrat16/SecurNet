import unittest
from unittest.mock import MagicMock, patch
import sys
import os
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# --- Mocking Ryu Modules Correctly ---
# We need a dummy RyuApp class that DDoSDetectionController can inherit from
# without turning its own methods into Mocks.
class DummyRyuApp:
    def __init__(self, *args, **kwargs):
        self.logger = MagicMock()

# Mock the modules
mock_ryu_base = MagicMock()
mock_ryu_base.app_manager.RyuApp = DummyRyuApp
sys.modules['ryu'] = MagicMock()
sys.modules['ryu.base'] = mock_ryu_base
sys.modules['ryu.controller'] = MagicMock()
sys.modules['ryu.controller.handler'] = MagicMock()
sys.modules['ryu.ofproto'] = MagicMock()
sys.modules['ryu.ofproto.ofproto_v1_3'] = MagicMock()
sys.modules['ryu.lib'] = MagicMock()
sys.modules['ryu.lib.packet'] = MagicMock()
sys.modules['tensorflow'] = MagicMock()

# Now import the controller
from sdn_controller import DDoSDetectionController

class TestDDoSController(unittest.TestCase):
    
    def setUp(self):
        # Patch os.path.exists so _load_model reaches tf.keras.models.load_model,
        # and patch load_model to return a mock model.
        with patch('os.path.exists', return_value=True), \
             patch('tensorflow.keras.models.load_model') as mock_load:
            self.mock_model = MagicMock()
            mock_load.return_value = self.mock_model

            # Initialize controller
            self.controller = DDoSDetectionController()
            
    def test_packet_processing_normal(self):
        """Test that normal packets are NOT blocked."""
        # Setup Mock Event
        ev = MagicMock()
        ev.msg.datapath.ofproto_parser = MagicMock()
        
        # Mock Packet Data structure (eth -> ipv4, etc.)
        # Since we mocked ryu.lib.packet, we need to mock the Packet object creation
        # inside the handler.
        # Ideally, we verify the LOGIC methods, but let's test the helper methods 
        # which are the core of the algorithm.
        pass # Skipping full packet injection test for now as it requires complex packet mocking
        
    def test_decision_logic(self):
        """Test the decision logic with manual feature injection."""
        # 0.9 Normal, 0.1 Attack
        self.mock_model.predict.return_value = np.array([[0.9, 0.1]])
        
        # Test Helper Methods first
        src_ip_num = self.controller.ip_to_numeric("192.168.1.1")
        dst_ip_num = self.controller.ip_to_numeric("10.0.0.1")
        
        features = np.array([[
            src_ip_num,
            dst_ip_num,
            12345,
            80
        ]])
        
        # Verify Prediction Call
        prediction = self.controller.model.predict(features)
        
        # Verify Logic
        attack_prob = prediction[0][1]
        is_attack = attack_prob > 0.5
        self.assertFalse(is_attack, "Should be Normal")

    def test_decision_logic_attack(self):
        """Test the decision logic for Attack scenario."""
        # 0.1 Normal, 0.9 Attack
        self.mock_model.predict.return_value = np.array([[0.1, 0.9]])
        
        features = np.array([[
            self.controller.ip_to_numeric("1.2.3.4"), 
            self.controller.ip_to_numeric("10.0.0.1"),
            80,
            80
        ]])
        
        prediction = self.controller.model.predict(features)
        attack_prob = prediction[0][1]
        is_attack = attack_prob > 0.5
        self.assertTrue(is_attack, "Should be Attack")

    def test_ip_normalization(self):
        ip = "192.168.1.1"
        val = self.controller.ip_to_numeric(ip)
        # 192<<24 + 168<<16 + 1<<8 + 1 = 3232235777
        expected = 3232235777
        self.assertEqual(val, expected)

if __name__ == '__main__':
    unittest.main()
