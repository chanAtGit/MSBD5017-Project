import { buildModule } from "@nomicfoundation/hardhat-ignition/modules";

export default buildModule("ResearchAuditModule", (m) => {
  const audit = m.contract("ResearchAudit");

  return { audit };
});
