import { LiveLab } from "../LiveLab";
import { PublicFooter, PublicHeader } from "./PublicPage";

/**
 * Public, login-free HemoScan LIVE demo.
 *
 * Everything runs in the visitor's browser — the simulator, the kymograph and
 * the speed estimate — so a jury can open one link and watch the measurement
 * happen, without an account and without any data leaving the device.
 */
export function LivePublic() {
  return (
    <div className="min-h-screen bg-carbon-canvas">
      <PublicHeader />
      <LiveLab />
      <PublicFooter />
    </div>
  );
}
