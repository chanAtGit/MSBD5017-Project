import { buildModule } from "@nomicfoundation/hardhat-ignition/modules";

const ZERO_ADDRESS = "0x0000000000000000000000000000000000000000";

export default buildModule("ResearchAuditModule", (m) => {
  const initialSubmitter = m.getParameter("initialSubmitter", ZERO_ADDRESS);

  const audit = m.contract("ResearchAudit", [initialSubmitter]);

  return { audit };
});
